import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace

from pydantic import JsonValue, TypeAdapter

from hebbian_rua.bindings import _native
from hebbian_rua.client.contract.station_api import (
    ActionSequenceRecord,
    CommandNotStarted,
    CommandOutcomeUnknown,
    CommandRecord,
    FinishedCommand,
    RecordedGripper,
)
from hebbian_rua.client.llm.robot_tools import (
    CallWrapper,
    CapturedObservation,
    RobotToolSession,
)
from hebbian_rua.client.llm.types import (
    RobotObservation,
    RobotToolCall,
    RobotToolResult,
    RobotToolSpec,
)
from hebbian_rua.client.station_client import StationClient
from hebbian_rua.skills import SkillRegistry
from hebbian_rua.skills.package import BAILOUT_INSTRUCTIONS

from .failures import failure_tags
from .models import CommandEvidence, SkillBailout, TraceStep
from .store import MemoryStore

_JSON = TypeAdapter(JsonValue)
_LOAD_SKILL = "load_skill"


def _evidence(record: CommandRecord, arm: str | None) -> CommandEvidence:
    phase = record.phase
    outcome = None
    finished = None
    achieved = None
    if isinstance(phase, FinishedCommand):
        outcome = phase.completion.outcome.value
        finished = phase.completion.finished_unix_nano
        if phase.achieved is not None:
            achieved = phase.achieved.model_dump(mode="json", exclude_none=True)
    elif isinstance(phase, CommandNotStarted):
        outcome = phase.outcome.value
        finished = phase.finished_unix_nano
    elif isinstance(phase, CommandOutcomeUnknown):
        finished = phase.finished_unix_nano
    return CommandEvidence(
        command_id=record.command_id,
        arm=arm,
        phase=phase.kind,
        outcome=outcome,
        finished_unix_nano=finished,
        achieved=achieved,
        gripper_target_radians=(
            record.command.target_angle_radians
            if isinstance(record.command, RecordedGripper)
            else None
        ),
    )


def _commands(data: object, arm: str) -> list[CommandEvidence]:
    if not isinstance(data, dict):
        return []
    if "compilation_id" in data and "steps" in data:
        sequence = ActionSequenceRecord.model_validate(data)
        return [
            _evidence(item.record, item.arm) for step in sequence.steps for item in step
        ]
    if "command_id" in data and "phase" in data:
        return [_evidence(CommandRecord.model_validate(data), arm)]
    if "group_id" in data and isinstance(data.get("commands"), list):
        return [
            _evidence(CommandRecord.model_validate(record), None)
            for record in data["commands"]
        ]
    return []


class EpisodeRobotTools:
    def __init__(
        self,
        robot: RobotToolSession,
        store: MemoryStore,
        *,
        task: str,
        workspace: str,
        skills: SkillRegistry | None = None,
        interpret_observation: Callable[[RobotObservation], Mapping[str, JsonValue]]
        | None = None,
        distill: Callable[[str], Awaitable[str | None]] | None = None,
        verify_grasp: Callable[[Sequence[CommandEvidence]], bool | None] | None = None,
        skill_id: str | None = None,
        recovery_source: str | None = None,
        embodiment: str | None = None,
        obstacle_contacts: Callable[[], int] | None = None,
    ) -> None:
        self.robot = robot
        self.store = store
        self.workspace = workspace
        self.skills = skills
        self.interpret_observation = interpret_observation
        self.distill = distill
        self.verify_grasp = verify_grasp
        self.embodiment = embodiment
        self.obstacle_contacts = obstacle_contacts
        self._observed_contacts = 0
        self._collision_failures = 0
        self.episode = store.start(task, workspace, recovery_source=recovery_source)
        self._catalog = skills.catalog() if skills is not None else {}
        if skill_id is not None and skills is not None:
            self._catalog = {skill_id: self._catalog[skill_id]}
        self._turn = asyncio.Lock()
        self._turn_number = 0
        self._finished = False
        self.trace_error: Exception | None = None
        self._observation: RobotObservation | None = None
        self._scene: dict[str, JsonValue] | None = None
        self._active_skill: str | None = None
        self._station_failures = 0
        self._grasp_failures = 0
        self.bailout: SkillBailout | None = None

    @property
    def arm(self) -> str:
        return self.robot.arm

    @property
    def station(self) -> StationClient:
        return self.robot.station

    @property
    def active_skill(self) -> str | None:
        return self._active_skill

    @property
    def tools(self) -> list[RobotToolSpec]:
        tools = self.robot.tools
        if self.skills is None:
            return tools
        if any(tool.name == _LOAD_SKILL for tool in tools):
            raise ValueError(f"Robot tool name {_LOAD_SKILL!r} is already in use")
        return [
            *tools,
            RobotToolSpec(
                _LOAD_SKILL,
                "Load a replay-verified advisory procedure by its catalog identifier.",
                {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                    "additionalProperties": False,
                },
            ),
        ]

    def reusable_context(self) -> str:
        return (
            "Verified skills are advisory. Check live observations before applying a procedure. "
            "The station controls admission and safety. Load an applicable skill before planning. "
            "Skill catalog:\n"
            + json.dumps(self._catalog, ensure_ascii=False, sort_keys=True)
        )

    async def observe(self, note: str = "") -> RobotObservation:
        return (await self.capture(note)).observation

    async def capture(
        self,
        note: str = "",
        extra_lines: Sequence[str] = (),
        *,
        wait_milliseconds: int | None = None,
    ) -> CapturedObservation:
        if self.bailout is not None:
            extra_lines = (
                *extra_lines,
                "Skill aborted. Plan recovery from this fresh observation.",
            )
        captured = await self.robot.capture(
            note, extra_lines, wait_milliseconds=wait_milliseconds
        )
        self._observation = captured.observation
        if self.interpret_observation is not None:
            self._scene = dict(self.interpret_observation(captured.observation))
        priors = await self.advisory_priors()
        if priors:
            observation = replace(
                captured.observation,
                text=captured.observation.text
                + "\nHistorical priors (check live): "
                + json.dumps(priors),
            )
            return replace(captured, observation=observation)
        return captured

    async def advisory_priors(self) -> dict[str, JsonValue]:
        current = self._observation
        if current is None or self._scene is None:
            return {}
        facts = await asyncio.to_thread(
            self.store.advisory_priors,
            workspace=self.workspace,
            revisions=current.revisions,
            live=self._scene,
        )
        return {key: prior.value for key, prior in facts.items()}

    async def _load_skill(
        self, call: RobotToolCall, expected: Mapping[str, int]
    ) -> RobotToolResult:
        try:
            if self.bailout is not None:
                raise ValueError(
                    "Skill use ended for this episode. Recover from live observations."
                )
            arguments = call.arguments
            if not isinstance(arguments, dict) or set(arguments) != {"id"}:
                raise ValueError("load_skill requires an id")
            skill_id = arguments["id"]
            if (
                not isinstance(skill_id, str)
                or skill_id not in self._catalog
                or self.skills is None
            ):
                raise ValueError("Unknown verified skill")
            package = await asyncio.to_thread(
                self.skills.load, skill_id, embodiment=self.embodiment
            )
            data = package.model_dump(mode="json")
            data["bailout_instructions"] = BAILOUT_INSTRUCTIONS
            if self.interpret_observation is not None:
                observed = await self.observe()
                if observed.revisions != dict(expected):
                    raise ValueError("Observe the current scene before loading a skill")
                live = await self.station.state()
                if any(
                    expected.get(arm.arm) != arm.revision
                    for arm in live.arms
                    if arm.arm in expected
                ):
                    raise ValueError(
                        "The arm revision changed; observe the scene again"
                    )
                if self._scene is None:
                    raise ValueError("The current scene is unavailable")
                compiled = package.compile(self._scene)
                data["resolved_parameters"] = compiled.parameters
            if self._active_skill is None:
                if self.obstacle_contacts is not None:
                    self._observed_contacts = self.obstacle_contacts()
                self._active_skill = skill_id
            elif self._active_skill != skill_id:
                raise ValueError("An advisory skill is already active for this episode")
            return RobotToolResult(
                call, json.dumps(data, ensure_ascii=False), False, data=data
            )
        except (OSError, ValueError, _native.HttpError) as error:
            return RobotToolResult(call, str(error), True, data=str(error))

    async def _recording_path(self) -> str | None:
        try:
            status = (await self.station.recording_status()).root
        except (ConnectionError, _native.HttpError):
            return None
        if status.state == "recording":
            return f"{status.name}/recording.mcap"
        return None

    def _check_skill(
        self, steps: list[TraceStep], active_skill: str | None
    ) -> SkillBailout | None:
        commands = sorted(
            (
                command
                for step in steps
                for command in step.commands
                if command.phase == "finished" and command.outcome is not None
            ),
            key=lambda command: int(command.finished_unix_nano or "0"),
        )
        reason = None
        for command in commands if active_skill is not None else ():
            self._station_failures = (
                0 if command.outcome == "completed" else self._station_failures + 1
            )
            if self._station_failures >= 2:
                reason = "station_outcome"
                break
        if self.verify_grasp is not None and commands:
            verified = self.verify_grasp(commands)
            if verified is not None:
                tags = (
                    [*steps[-1].failure_tags, "grasp_slip"]
                    if not verified
                    else steps[-1].failure_tags
                )
                steps[-1] = steps[-1].model_copy(
                    update={"grasp_verified": verified, "failure_tags": tags}
                )
                self._grasp_failures = 0 if verified else self._grasp_failures + 1
                if self._grasp_failures >= 2 and reason is None:
                    reason = "grasp_verification"
        if active_skill is not None and self._check_collisions(steps):
            reason = "obstacle_contact"
        if reason is None or active_skill is None:
            return None
        self._active_skill = None
        self.bailout = SkillBailout(
            skill_id=active_skill, turn=self._turn_number, reason=reason
        )
        return self.bailout

    def _check_collisions(self, steps: list[TraceStep]) -> bool:
        contacts = 0
        if self.obstacle_contacts is not None:
            observed = self.obstacle_contacts()
            contacts = max(0, observed - self._observed_contacts)
            self._observed_contacts = observed
        tagged = sum("collision" in step.failure_tags for step in steps)
        # WHY: A station diagnostic and the simulator can report the same contact.
        if contacts > tagged:
            if not tagged:
                steps[-1] = steps[-1].model_copy(
                    update={"failure_tags": [*steps[-1].failure_tags, "collision"]}
                )
            self._collision_failures += contacts
            return self._collision_failures >= 2
        for step in steps:
            if "collision" in step.failure_tags:
                self._collision_failures += 1
                if self._collision_failures >= 2:
                    return True
            elif step.commands:
                self._collision_failures = 0
        return False

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        async with self._turn:
            if self._finished:
                raise ValueError("This episode has already finished")
            self._turn_number += 1
            revisions = dict(expected_revisions or {})
            if (
                expected_revision is not None
                and revisions.setdefault(self.arm, expected_revision)
                != expected_revision
            ):
                raise ValueError("Conflicting revisions for the selected arm")
            mcap = await self._recording_path() if calls else None
            scene = self._scene
            active_skill = self._active_skill
            motion = [
                call
                for call in calls
                if call.name != _LOAD_SKILL or self.skills is None
            ]
            dispatched = iter(
                await self.robot.execute(motion, wrap, expected_revisions=revisions)
                if motion
                else []
            )
            results = [
                await self._load_skill(call, revisions)
                if call.name == _LOAD_SKILL and self.skills is not None
                else next(dispatched)
                for call in calls
            ]
            if results:
                try:
                    steps = [
                        TraceStep(
                            call_id=result.call.call_id,
                            tool=result.call.name,
                            turn=self._turn_number,
                            requested=_JSON.validate_python(result.call.arguments),
                            expected_revisions=revisions,
                            observed_revisions=result.observed_revisions,
                            scene_observation=scene,
                            mcap_path=mcap,
                            result=_JSON.validate_python(result.data),
                            is_error=result.is_error,
                            halted=result.halt,
                            interrupted=result.interrupted,
                            commands=_commands(result.data, self.arm),
                            failure_tags=failure_tags(
                                _JSON.validate_python(result.data)
                            ),
                        )
                        for result in results
                    ]
                    bailout = self._check_skill(steps, active_skill)
                    if bailout is not None:
                        results[-1] = replace(
                            results[-1],
                            text=results[-1].text
                            + "\nSkill bailout. "
                            + BAILOUT_INSTRUCTIONS,
                        )
                    await asyncio.to_thread(
                        self.store.append, self.episode, steps, bailout=bailout
                    )
                except (ValueError, sqlite3.Error) as error:
                    # WHY: A logging error can happen after actuation. Return the real outcome.
                    self.trace_error = error
            return results

    async def record_grasp_check(self, holding: bool) -> None:
        async with self._turn:
            if self._finished:
                raise ValueError("This episode has already finished")
            observation = await self.observe()
            self._turn_number += 1
            scene = dict(self._scene or {})
            scene["grasped"] = holding
            self._grasp_failures = 0 if holding else self._grasp_failures + 1
            bailout = None
            if self._active_skill is not None and self._grasp_failures >= 2:
                bailout = SkillBailout(
                    skill_id=self._active_skill,
                    turn=self._turn_number,
                    reason="grasp_verification",
                )
                self.bailout = bailout
                self._active_skill = None
            step = TraceStep(
                call_id=f"grasp-check-{self._turn_number}",
                tool="verify_grasp",
                turn=self._turn_number,
                requested=None,
                expected_revisions={},
                observed_revisions=observation.revisions,
                scene_observation=scene,
                result=holding,
                is_error=not holding,
                halted=False,
                interrupted=False,
                commands=[],
                grasp_verified=holding,
                failure_tags=[] if holding else ["grasp_slip"],
            )
            await asyncio.to_thread(
                self.store.append, self.episode, [step], bailout=bailout
            )

    async def finish(self, *, success: bool) -> str | None:
        async with self._turn:
            await asyncio.to_thread(
                self.store.finish,
                self.episode,
                success=success and self.trace_error is None,
            )
            self._finished = True
        if self.trace_error is not None:
            raise RuntimeError("Episode telemetry is incomplete") from self.trace_error
        if success and self.distill is not None:
            return await self.distill(self.episode)
        return None
