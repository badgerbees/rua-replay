from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

type Revision = Annotated[int, Field(ge=0)]
type FailureTag = Literal[
    "reach", "jaw_width", "wrist_orientation", "singularity", "collision", "grasp_slip"
]


class AdvisoryFact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace: str
    key: str
    value: JsonValue
    source: str
    observed_unix_ns: Annotated[int, Field(ge=0)]
    expires_unix_ns: Annotated[int, Field(gt=0)]
    revisions: dict[str, Revision]


class CommandEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    command_id: str
    arm: str | None
    phase: str
    outcome: str | None
    finished_unix_nano: str | None
    achieved: JsonValue = None
    gripper_target_radians: float | None = None


class TraceStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str
    tool: str
    turn: Annotated[int, Field(ge=1)] | None = None
    requested: JsonValue
    expected_revisions: dict[str, Revision]
    observed_revisions: dict[str, Revision] | None = None
    scene_observation: dict[str, JsonValue] | None = None
    mcap_path: str | None = None
    result: JsonValue
    is_error: bool
    halted: bool
    interrupted: bool
    commands: list[CommandEvidence]
    grasp_verified: bool | None = None
    failure_tags: list[FailureTag] = Field(default_factory=list)


class SkillBailout(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event: Literal["skill_bailout"] = "skill_bailout"
    skill_id: str
    turn: int
    reason: Literal["grasp_verification", "station_outcome", "obstacle_contact"]


class EpisodeTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    task: str
    workspace: str
    success: bool | None
    steps: list[TraceStep]
    bailouts: list[SkillBailout] = Field(default_factory=list)
    recovery_source: EpisodeTrace | None = None

    @property
    def refinement_bailout(self) -> SkillBailout | None:
        events = (
            self.bailouts
            if self.recovery_source is None
            else self.recovery_source.bailouts
        )
        return events[-1] if events else None


class IndexedFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    episode_id: str
    step: TraceStep
