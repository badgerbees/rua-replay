import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    model_validator,
)

type SkillId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,79}$")]
type Nonempty = Annotated[str, Field(min_length=1)]


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    observation: Nonempty
    equals: JsonValue

    def matches(self, observations: Mapping[str, JsonValue]) -> bool:
        if self.observation not in observations:
            return False
        value = observations[self.observation]
        return type(value) is type(self.equals) and value == self.equals


class Parameter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    observation: Nonempty
    offset_metres: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = Field(
        default=None, strict=False
    )

    def resolve(self, observations: Mapping[str, JsonValue]) -> JsonValue:
        if (
            self.observation not in observations
            or observations[self.observation] is None
        ):
            raise ValueError(f"Missing live observation {self.observation!r}")
        value = observations[self.observation]
        if self.offset_metres is None:
            return value
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError(
                f"Observation {self.observation!r} must be an XYZ position"
            )
        position: list[JsonValue] = []
        for axis, offset in zip(value, self.offset_metres, strict=True):
            if isinstance(axis, bool) or not isinstance(axis, int | float):
                raise ValueError(
                    f"Observation {self.observation!r} must be an XYZ position"
                )
            coordinate = axis + offset
            if not math.isfinite(coordinate):
                raise ValueError(f"Observation {self.observation!r} must be finite")
            position.append(coordinate)
        return position


class BailoutContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    consecutive_failures: Literal[2] = 2


BAILOUT_INSTRUCTIONS = (
    "Abort the current skill after two consecutive failed grasp checks or two "
    "consecutive non-completed station outcomes, or two consecutive obstacle "
    "contacts or collision diagnostics. Take a fresh observation and recover "
    "from the live scene. Do not reload the skill in this episode."
)


class PlacementProgram(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    pickup_approach: Nonempty
    lift_clearance: Nonempty
    transfer: Annotated[
        tuple[Nonempty, ...], Field(min_length=1, max_length=4, strict=False)
    ]
    release: Nonempty
    retreat: Nonempty


class SkillManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: SkillId
    description: Nonempty
    preconditions: list[Condition]
    parameters: dict[Nonempty, Parameter]
    postconditions: Annotated[list[Condition], Field(min_length=1)]
    version: Annotated[int, Field(ge=1)] = 1
    refines: SkillId | None = None
    bailout: BailoutContract = BailoutContract()
    program: PlacementProgram | None = None

    @model_validator(mode="after")
    def check_program(self) -> "SkillManifest":
        if self.program is None:
            return self
        program = self.program
        targets = {
            program.pickup_approach,
            program.lift_clearance,
            *program.transfer,
            program.release,
            program.retreat,
        }
        if unknown := targets - self.parameters.keys():
            raise ValueError(
                f"Unknown program parameters: {', '.join(sorted(unknown))}"
            )
        if not any(
            item.observation == "placed" and item.equals is True
            for item in self.postconditions
        ):
            raise ValueError("Placement programs require the placed=true postcondition")
        return self


@dataclass(frozen=True)
class CompiledSkill:
    id: str
    procedure: str
    parameters: dict[str, JsonValue]
    postconditions: tuple[Condition, ...]

    def satisfied(self, observations: Mapping[str, JsonValue]) -> bool:
        return all(condition.matches(observations) for condition in self.postconditions)


class SkillPackage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    manifest: SkillManifest
    procedure: Annotated[
        str, StringConstraints(min_length=1, max_length=32_768, strip_whitespace=True)
    ]

    def compile(self, observations: Mapping[str, JsonValue]) -> CompiledSkill:
        missing = [
            condition.observation
            for condition in self.manifest.preconditions
            if not condition.matches(observations)
        ]
        if missing:
            raise ValueError(f"Unsatisfied skill preconditions: {', '.join(missing)}")
        return CompiledSkill(
            self.manifest.id,
            self.procedure,
            {
                name: parameter.resolve(observations)
                for name, parameter in self.manifest.parameters.items()
            },
            tuple(self.manifest.postconditions),
        )


class EmbodimentOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    guidance: Annotated[
        str, StringConstraints(max_length=4096, strip_whitespace=True)
    ] = ""
    parameters: dict[Nonempty, Parameter] = Field(default_factory=dict)
    clearance_checks: dict[Nonempty, Annotated[FiniteFloat, Field(ge=-180, le=180)]] = (
        Field(default_factory=dict)
    )

    def apply(self, base: SkillPackage) -> SkillPackage:
        if not (self.guidance or self.parameters or self.clearance_checks):
            return base
        if not self.guidance:
            raise ValueError("An embodiment patch must describe its geometry guidance")
        bindings = base.manifest.parameters | self.parameters
        if (
            not self.clearance_checks
            or not self.clearance_checks.keys() <= bindings.keys()
        ):
            raise ValueError(
                "An embodiment must name resolved parameters for station previews"
            )
        if not self.parameters.keys() <= self.clearance_checks.keys():
            raise ValueError("Every patched position must have a station preview")
        return SkillPackage(
            manifest=base.manifest.model_copy(
                update={
                    "parameters": bindings,
                    "version": base.manifest.version + 1,
                }
            ),
            procedure=base.procedure
            + "\n\n## Embodiment overrides\n\n"
            + self.guidance,
        )
