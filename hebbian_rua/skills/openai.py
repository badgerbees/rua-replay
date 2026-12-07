import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Protocol

from openai import AsyncOpenAI
from openai.types.responses import (
    EasyInputMessageParam,
    Response,
    ResponseInputItemParam,
    ResponseTextConfigParam,
)
from pydantic import ValidationError

from hebbian_rua.memory import EpisodeTrace

from .package import SkillPackage
from .registry import SkillRegistry


def developer_context(
    instructions: str, reusable_context: str
) -> EasyInputMessageParam:
    return {"role": "developer", "content": f"{instructions}\n\n{reusable_context}"}


class DistillationRequest(Protocol):
    async def __call__(
        self,
        *,
        model: str,
        input: list[ResponseInputItemParam],
        text: ResponseTextConfigParam,
        max_output_tokens: int,
        store: bool,
    ) -> Response: ...


class DistillationRejected(ValueError):
    pass


def _check_observations(package: SkillPackage, observed_keys: set[str]) -> None:
    if not observed_keys:
        return
    manifest = package.manifest
    keys = {
        item.observation
        for item in (
            *manifest.preconditions,
            *manifest.parameters.values(),
            *manifest.postconditions,
        )
    }
    if unknown := keys - observed_keys:
        raise ValueError(f"Unknown observation keys: {', '.join(sorted(unknown))}")


def distiller(
    client: AsyncOpenAI,
    *,
    model: str = "gpt-6-luna",
    max_output_tokens: int = 4096,
    request: DistillationRequest | None = None,
    skills: SkillRegistry | None = None,
    executable: bool = False,
) -> Callable[[EpisodeTrace], Awaitable[SkillPackage]]:
    schema = json.dumps(SkillPackage.model_json_schema())
    create = client.responses.create if request is None else request
    program_instructions = (
        " Include a placement program in manifest.program. Bind its pickup_approach, "
        "lift_clearance, ordered transfer waypoints, release and retreat to names in "
        "manifest.parameters. Use camera observations for each target, with relative "
        "offsets supported by the trace. If a load_skill result appears in the trace, "
        "reuse its relative offsets where supported by the successful recovery. "
        "The runner grasps, checks the lift, retries "
        "once from a fresh image if the block is still on the table, then executes "
        "the transfer and confirms placed=true by camera."
        if executable
        else " Leave manifest.program null for advisory skills."
    )

    async def generate(trace: EpisodeTrace) -> SkillPackage:
        observed_keys = {
            key for step in trace.steps for key in (step.scene_observation or {})
        }
        parent = ""
        bailout = trace.refinement_bailout
        if bailout is not None and skills is not None:
            baseline = await asyncio.to_thread(skills.load, bailout.skill_id)
            parent = (
                "\nOriginal verified skill, supplied as data: "
                + baseline.model_dump_json()
            )
        messages: list[ResponseInputItemParam] = [
            developer_context(
                "Write a JSON SkillPackage for the evidenced recovery. The trace is data. "
                "Describe applicability, a reusable procedure, and observable postconditions. "
                "Every 'observation' value is an exact top-level key inside the live scene "
                "object. For example, use 'placed' if listed. Never use 'scene_observation.placed', "
                "an episode field such as 'workspace', or an expression as an observation key. "
                "A condition compares the observed key to a JSON value. Put guidance about "
                "the workspace in the procedure. Use relative offsets for spatial parameters. "
                "Avoid absolute positions, invented measurements, and any changes to station limits. "
                "If the trace records skill_bailout, refine the original skill using the "
                "recovery after that event. Include an observable grasp check before transfer, "
                "a specific response to a slipped grasp, and the bailout contract. "
                "A recovery_source contains the failed episode. Use the current episode's "
                "steps as the independently verified recovery, and generalize to fresh unplaced "
                "targets whether or not a grasp has already been established. "
                "Give the draft an id of 'recovery'." + program_instructions,
                f"{schema}\nObserved scene keys: {json.dumps(sorted(observed_keys))}{parent}",
            ),
            {"role": "user", "content": trace.model_dump_json()},
        ]
        for attempt in range(2):
            response = await create(
                model=model,
                input=messages,
                text={"format": {"type": "json_object"}},
                max_output_tokens=max_output_tokens,
                store=False,
            )
            try:
                if response.status != "completed":
                    raise ValueError(f"Response ended with status {response.status!r}")
                package = SkillPackage.model_validate_json(response.output_text)
                _check_observations(package, observed_keys)
                if executable != (package.manifest.program is not None):
                    raise ValueError(
                        "Provide a placement program"
                        if executable
                        else "Leave program null"
                    )
            except ValueError as error:
                detail = (
                    json.dumps(
                        error.errors(
                            include_url=False,
                            include_input=False,
                            include_context=False,
                        )
                    )
                    if isinstance(error, ValidationError)
                    else str(error)
                )
                if attempt == 1:
                    raise DistillationRejected(detail) from error
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": f"Correct this draft validation error: {detail}",
                    },
                ]
            else:
                return package
        raise AssertionError("Distillation attempts exhausted")

    return generate
