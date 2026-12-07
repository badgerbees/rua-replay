import asyncio
import json
import os
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cyclopts
from benchmark import Score, score_episode
from benchmark_budget import BudgetedResponses
from benchmark_camera_transfer import MOTION, SKILL_ID, Placement, PlacementStopped
from camera_server import CAMERA_SOCKET_NAME
from evaluate_procedural import TASK, report_event
from openai import AsyncOpenAI
from pick_place import PickPlaceLayout
from pick_place_vision import (
    SIDE_CAMERA,
    TABLE_CAMERA,
    CameraObservations,
    PerceptionError,
    camera_frame,
)
from pydantic import JsonValue, TypeAdapter

from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.llm.hybrid import run_responses
from hebbian_rua.client.llm.robot_tools import (
    CallWrapper,
    CapturedObservation,
    RobotTools,
)
from hebbian_rua.client.llm.types import RobotToolCall, RobotToolResult, RobotToolSpec
from hebbian_rua.client.station_client import StationClient
from hebbian_rua.memory import MemoryStore
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import ReplayResult, SkillPackage, SkillRegistry
from hebbian_rua.skills.distillation import DistillationWorker
from hebbian_rua.skills.openai import developer_context, distiller

command_line = cyclopts.App(
    help="Benchmark UR5e camera control and replay executable skill drafts."
)
MODEL = "gpt-6.2-sol"
type Condition = Literal["raw", "so101", "ur5e", "executor"]
CONDITIONS: tuple[Condition, ...] = ("raw", "so101", "ur5e")
SEEDS = (50, 51, 52, 53, 54)
REPLAY_SEEDS = (55, 56, 57, 58, 59)
FAULT_SEEDS = frozenset({51, 53, 56, 58})
TOOLS = frozenset({"action_sequence", "preview_pose"})
RUN_SKILL = "run_verified_skill"
BUNDLED_SKILLS = Path(__file__).with_name("skills")


@dataclass(frozen=True)
class ExecutionSkill:
    package: SkillPackage
    registry: SkillRegistry | None

    def __post_init__(self) -> None:
        if self.package.manifest.program is None:
            raise ValueError("The selected skill has no executable placement program")

    @property
    def id(self) -> str:
        return self.package.manifest.id


XYZ = TypeAdapter(tuple[float, float, float])
INSTRUCTIONS = (
    "Control this UR5e with RUA action_sequence and preview_pose. "
    "Camera frames and camera-derived estimates are your only task observations. "
    "Estimates use world +X forward, +Y left, +Z up. action_sequence positions "
    "use millimetres. Opening 1 means open and 0 closed. Preview poses. Use one "
    "action_sequence per turn, with bounded speed. Close using a dedicated "
    "gripper_opening step. After closing, lift and check "
    "the lifted block in the camera before carrying. A close command does not "
    "prove a grasp. If a grasp misses, observe again and retry. Verify that the "
    "block is in the tray after opening and retreating. Stop if a station fault "
    "prevents safe continuation. The camera is approximate."
)
GUIDANCE_ONLY = (
    " "
    "Any named shortcut in skill guidance describes a procedure to execute "
    "with the common tools in this benchmark."
)


def first_close(arguments: object) -> int | None:
    if not isinstance(arguments, dict) or not isinstance(arguments.get("steps"), list):
        return None
    for index, step in enumerate(arguments["steps"]):
        if isinstance(step, dict):
            opening = step.get("gripper_opening")
            if type(opening) in (int, float) and 0 <= opening <= 0.15:
                return index
    return None


class CameraSession(EpisodeRobotTools):
    def __init__(
        self,
        robot: RobotTools,
        store: MemoryStore,
        socket: Path,
        *,
        inject_miss: bool,
        registry: SkillRegistry | None = None,
    ) -> None:
        self.skill_scene: dict[str, JsonValue] = {}
        super().__init__(
            robot,
            store,
            task=TASK,
            workspace="ur5e-camera",
            skills=registry,
            embodiment="ur5e" if registry is not None else None,
            interpret_observation=(lambda _: self.skill_scene)
            if registry is not None
            else None,
        )
        self.vision = CameraObservations(partial(camera_frame, socket))
        self.inject_miss = inject_miss
        self.injected = False
        self.grasps = 0
        self.placed = False
        self.release_requested = False
        self.cached_scene: dict[str, JsonValue] = {}

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [tool for tool in super().tools if tool.name in TOOLS]

    async def capture(
        self,
        note: str = "",
        extra_lines: Sequence[str] = (),
        *,
        wait_milliseconds: int | None = None,
    ) -> CapturedObservation:
        base = await super().capture(
            note, extra_lines, wait_milliseconds=wait_milliseconds
        )
        table, side = await asyncio.gather(
            self.vision.capture(TABLE_CAMERA), self.vision.capture(SIDE_CAMERA)
        )
        frames = {TABLE_CAMERA: table, SIDE_CAMERA: side}

        async def captured(name: str) -> bytes:
            return frames[name]

        vision = CameraObservations(captured)
        arm = await self.station.arm(self.arm).state()
        if arm.tool is None:
            raise RuntimeError("UR5e station returned no tool pose")
        x, y, z = XYZ.validate_python(arm.tool.position)
        holding = (
            self.grasps > 0
            and arm.gripper_opening is not None
            and arm.gripper_opening < 0.3
            and z > 0.037
            and await vision.block_at_height(x, y, z)
        )
        scene: dict[str, JsonValue] = {"grasped": holding}
        if holding:
            scene["block_near_tool_metres"] = [round(axis, 4) for axis in (x, y, z)]
        else:
            try:
                self.cached_scene = await vision.table()
                scene.update(self.cached_scene)
            except PerceptionError as error:
                scene["localization_error"] = str(error)
        if (
            self.release_requested
            and not holding
            and "tray_position_metres" in self.cached_scene
        ):
            tx, ty, _ = XYZ.validate_python(self.cached_scene["tray_position_metres"])
            try:
                self.placed = await vision.placed(tx, ty)
            except PerceptionError:
                self.placed = False
        scene["placed"] = self.placed
        scene["grasped"] = holding
        return replace(
            base,
            observation=replace(
                base.observation,
                text=base.observation.text
                + "\nCamera estimates (metres): "
                + json.dumps(scene),
                cameras=frames,
            ),
        )

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        if (
            any(call.name not in TOOLS for call in calls)
            or sum(call.name == "action_sequence" for call in calls) > 1
        ):
            return [
                RobotToolResult(
                    call,
                    "Use at most one action_sequence and only the supplied tools.",
                    True,
                    data=None,
                )
                for call in calls
            ]
        submitted = list(calls)
        changed: set[str] = set()
        for index, call in enumerate(calls):
            if call.name != "action_sequence" or not isinstance(call.arguments, dict):
                continue
            close = first_close(call.arguments)
            if close is not None:
                self.grasps += 1
                self.release_requested = False
                if self.inject_miss and not self.injected:
                    self.injected = True
                    changed.add(call.call_id)
                    submitted[index] = replace(
                        call,
                        arguments={
                            **call.arguments,
                            "steps": [
                                *call.arguments["steps"][:close],
                                {"gripper_opening": 0.65},
                            ],
                        },
                    )
                    continue
            if self.grasps and isinstance(call.arguments.get("steps"), list):
                self.release_requested |= any(
                    isinstance(step, dict)
                    and type(opening := step.get("gripper_opening")) in (int, float)
                    and opening >= 0.8
                    for step in call.arguments["steps"]
                )
        results = await super().execute(
            submitted,
            wrap,
            expected_revision=expected_revision,
            expected_revisions=expected_revisions,
        )
        return [
            replace(
                result,
                text=result.text + "\nThe grasp did not close. Observe and retry.",
            )
            if result.call.call_id in changed
            else result
            for result in results
        ]


class ExecutableCameraSession(CameraSession):
    def __init__(
        self,
        robot: RobotTools,
        store: MemoryStore,
        socket: Path,
        *,
        inject_miss: bool,
        skill: ExecutionSkill,
    ) -> None:
        super().__init__(
            robot, store, socket, inject_miss=inject_miss, registry=skill.registry
        )
        self.skill = skill
        self.interpret_observation = lambda _: self.skill_scene
        self.running_skill = False
        self.skill_invocations = 0
        self.skill_result: dict[str, JsonValue] | None = None

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [
            *super().tools,
            RobotToolSpec(
                RUN_SKILL,
                "Run the verified camera-driven pick-and-place procedure on UR5e. Call on its own.",
                {
                    "type": "object",
                    "properties": {"id": {"type": "string", "enum": [self.skill.id]}},
                    "required": ["id"],
                    "additionalProperties": False,
                },
            ),
        ]

    async def capture(
        self,
        note: str = "",
        extra_lines: Sequence[str] = (),
        *,
        wait_milliseconds: int | None = None,
    ) -> CapturedObservation:
        if self.running_skill:
            # WHY: Internal motion needs fresh station revisions. The executor
            # fetches camera frames at its own observation and verification steps.
            return await EpisodeRobotTools.capture(
                self, note, extra_lines, wait_milliseconds=wait_milliseconds
            )
        return await super().capture(
            note, extra_lines, wait_milliseconds=wait_milliseconds
        )

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        if self.running_skill and len(calls) == 1 and calls[0].name == "load_skill":
            return await EpisodeRobotTools.execute(
                self,
                calls,
                wrap,
                expected_revision=expected_revision,
                expected_revisions=expected_revisions,
            )
        if not any(call.name == RUN_SKILL for call in calls):
            return await super().execute(
                calls,
                wrap,
                expected_revision=expected_revision,
                expected_revisions=expected_revisions,
            )
        if len(calls) != 1 or calls[0].arguments != {"id": self.skill.id}:
            return [
                RobotToolResult(
                    call, "Call the verified skill by ID on its own.", True, data=None
                )
                for call in calls
            ]
        [call] = calls
        if self.skill_invocations or self.grasps or self.placed:
            return [
                RobotToolResult(
                    call,
                    "The verified runner requires a fresh pickup episode. Observe before recovering.",
                    True,
                    data=None,
                )
            ]
        self.running_skill = True
        try:
            current = await self.observe()
            if (
                expected_revisions is not None
                and dict(expected_revisions) != current.revisions
            ) or (
                expected_revision is not None
                and expected_revision != current.revisions.get(self.arm)
            ):
                return [
                    RobotToolResult(
                        call,
                        "Arm revision changed. Observe before calling the skill.",
                        True,
                        data=None,
                    )
                ]
            self.skill_invocations += 1
            placement = Placement(
                self,
                self.skill.package,
                MOTION["ur5e"],
                self.skill_scene,
                None,
                self.vision,
            )
            try:
                await placement.run()
            except (PlacementStopped, ValueError) as error:
                self.skill_result = {
                    "placed": False,
                    "attempts": placement.attempts,
                    "detail": str(error),
                }
                return [
                    RobotToolResult(
                        call,
                        json.dumps(self.skill_result) + "\nObserve before recovering.",
                        True,
                        data=self.skill_result,
                        halt=isinstance(error, PlacementStopped) and error.halt,
                        interrupted=isinstance(error, PlacementStopped)
                        and error.interrupted,
                    )
                ]
            self.placed = True
            self.cached_scene = dict(self.skill_scene)
            self.skill_result = {"placed": True, "attempts": placement.attempts}
            return [
                RobotToolResult(
                    call, json.dumps(self.skill_result), False, data=self.skill_result
                )
            ]
        finally:
            self.running_skill = False


async def preflight_session(session: CameraSession, seed: int) -> None:
    observed = await session.observe()
    if len(observed.cameras) != 2 or "block_position_metres" not in observed.text:
        raise RuntimeError("Camera preflight found no usable scene")
    close = RobotToolCall(
        "preflight-close", "action_sequence", {"steps": [{"gripper_opening": 0.0}]}
    )
    if isinstance(session, ExecutableCameraSession):
        call = RobotToolCall("preflight-skill", RUN_SKILL, {"id": session.skill.id})
        if seed == SEEDS[0]:
            [stale] = await session.execute(
                [call],
                expected_revisions={session.arm: observed.revisions[session.arm] + 1},
            )
            mixed = await session.execute(
                [call, close], expected_revisions=observed.revisions
            )
            if not stale.is_error or not all(item.is_error for item in mixed):
                raise RuntimeError("Executable skill accepted an invalid call")
        await session.execute([call], expected_revisions=observed.revisions)
    elif session.inject_miss:
        [injected] = await session.execute(
            [close], expected_revisions=observed.revisions
        )
        if (
            not session.injected
            or injected.is_error
            or "did not close" not in injected.text
        ):
            raise RuntimeError("Missed-grasp injection failed preflight")


async def trial(
    binary: Path,
    profile: Path,
    seed: int,
    condition: Condition,
    store: MemoryStore,
    budget: BudgetedResponses | None,
    max_turns: int,
    executable: ExecutionSkill | None = None,
) -> tuple[dict[str, object], Score]:
    guidance = ""
    if condition in ("so101", "ur5e"):
        registry = SkillRegistry(BUNDLED_SKILLS)
        skill = registry.load("pick_and_place_obstacle", embodiment=condition)
        guidance = (
            "\nVerified skill guidance:\n"
            + skill.procedure
            + "\nBindings: "
            + json.dumps(
                {
                    name: value.model_dump(mode="json")
                    for name, value in skill.manifest.parameters.items()
                }
            )
        )
    elif condition == "executor":
        assert executable is not None
        guidance = (
            "\nA verified camera-driven skill is available for this task. "
            f"Call {RUN_SKILL} with id {executable.id} on its own before issuing motion commands. "
            "Use ordinary station tools for recovery if the local skill stops without a fault."
        )
    with TemporaryDirectory(prefix="rua-camera-eval-") as directory:
        work = Path(directory)
        session: CameraSession | None = None
        turns = 0
        cost = Decimal(0)
        elapsed = 0.0
        time_to_placement: float | None = None

        async def run(
            station: StationClient,
            _layout: PickPlaceLayout,
            read_score: Callable[[], Score],
        ) -> None:
            nonlocal session, turns, cost, elapsed
            arm = station.arm(await station.resolve_arm_name())
            async with station.holding_lease("Camera actor benchmark") as lease:
                if (await arm.state()).mode != ArmMode.holding and not (
                    await arm.enable()
                ).completed:
                    raise RuntimeError("Could not enable the simulated UR5e")
                robot = RobotTools(station, lease, arm.name)
                socket = work / "station" / CAMERA_SOCKET_NAME
                if condition == "executor":
                    assert executable is not None
                    session = ExecutableCameraSession(
                        robot,
                        store,
                        socket,
                        inject_miss=seed in FAULT_SEEDS,
                        skill=executable,
                    )
                else:
                    session = CameraSession(
                        robot, store, socket, inject_miss=seed in FAULT_SEEDS
                    )
                if budget is None:
                    await preflight_session(session, seed)
                    return
                context = json.dumps(await robot.context(), ensure_ascii=False)
                start = time.monotonic()

                async def watch_placement() -> None:
                    nonlocal time_to_placement
                    while not read_score().placed:
                        await asyncio.sleep(0.05)
                    time_to_placement = time.monotonic() - start

                timer = asyncio.create_task(watch_placement())
                try:
                    receipts = await run_responses(
                        session,
                        budget.create,
                        [
                            developer_context(
                                INSTRUCTIONS
                                + (GUIDANCE_ONLY if condition != "executor" else ""),
                                context + guidance,
                            ),
                            {"role": "user", "content": TASK},
                        ],
                        context=lambda: (
                            None
                            if session is not None
                            and (
                                session.placed
                                or (
                                    isinstance(session, ExecutableCameraSession)
                                    and session.skill_result is not None
                                    and session.skill_result["placed"] is True
                                )
                            )
                            else "Use the latest camera observation."
                        ),
                        max_turns=max_turns,
                        actor=lambda: MODEL,
                    )
                finally:
                    timer.cancel()
                    with suppress(asyncio.CancelledError):
                        await timer
                elapsed = time.monotonic() - start
                turns = len(receipts)
                cost = sum(
                    (
                        budget.response_cost(turn.model, turn.response)
                        for turn in receipts
                    ),
                    Decimal(0),
                )

        score: Score = await score_episode(
            binary, seed, run, profile=profile, work_directory=work
        )
        assert session is not None
        success = score.success
        if budget is None and isinstance(session, ExecutableCameraSession):
            success &= (
                session.skill_result is not None
                and session.skill_result["placed"] is True
            )
        await session.finish(success=success)
        return {
            "episode": session.episode,
            "condition": condition,
            "seed": seed,
            "first_miss_scheduled": seed in FAULT_SEEDS,
            "first_miss_injected": session.injected,
            "success": success,
            "obstacle_contacts": score.obstacle_contacts,
            "retries": max(0, session.grasps - 1),
            "elapsed_seconds": round(elapsed, 2),
            "time_to_placement_seconds": (
                round(time_to_placement, 2)
                if score.success and time_to_placement is not None
                else None
            ),
            "turns": turns,
            "cost_usd": str(cost),
            "skill_invocations": (
                session.skill_invocations
                if isinstance(session, ExecutableCameraSession)
                else 0
            ),
            "skill_result": (
                session.skill_result
                if isinstance(session, ExecutableCameraSession)
                else None
            ),
        }, score


def check_simulator_profile(profile: Path) -> None:
    candidate = tomllib.loads(profile.read_text(encoding="utf-8"))
    reference_path = Path(__file__).with_name("profiles") / "ur5e-pick-place.toml"
    reference = tomllib.loads(reference_path.read_text(encoding="utf-8"))
    if candidate.get("driver") != "simulator" or any(
        candidate.get(key) != reference[key]
        for key in ("joint_names", "tool_frame", "jaw_closing_axis")
    ):
        raise ValueError(
            "The executable skill requires the prepared UR5e simulator profile"
        )


async def verify_camera_program(
    registry: SkillRegistry,
    skill_id: str,
    binary: Path,
    profile: Path,
    store: MemoryStore,
) -> None:
    async def replay(case_id: str, package: SkillPackage) -> ReplayResult:
        result, score = await trial(
            binary,
            profile,
            int(case_id),
            "executor",
            store,
            None,
            0,
            ExecutionSkill(package, None),
        )
        print(json.dumps(result), flush=True)
        return ReplayResult(
            score.observations,
            result["success"] is True
            and result["first_miss_injected"] == result["first_miss_scheduled"],
            score.obstacle_contacts,
        )

    destination = await registry.verify_program(
        skill_id, tuple(map(str, REPLAY_SEEDS)), replay
    )
    print(f"Verified {destination}", flush=True)


async def distill_camera_episode(
    episode: str,
    store: MemoryStore,
    registry: SkillRegistry,
    work: Path,
    cap_usd: Decimal,
) -> None:
    if store.trace(episode).workspace != "ur5e-camera":
        raise ValueError("Choose an episode from the UR5e camera benchmark")
    load_environment()
    async with AsyncOpenAI() as client:
        budget = BudgetedResponses(
            client, database=work / "spend.sqlite3", cap_usd=cap_usd
        )
        worker = DistillationWorker(
            store,
            registry,
            distiller(client, request=budget.create, skills=registry, executable=True),
        )
        with budget.phase("distillation"):
            draft = await worker.run(episode)
    if draft is None:
        raise ValueError("This episode has no undistilled successful recovery")
    print(f"Draft {draft}", flush=True)


@command_line.default
async def main(
    *,
    station_binary: Path,
    ur5e_profile: Path,
    work_directory: Path,
    max_turns: int = 14,
    cap_usd: Decimal = Decimal("3"),
    preflight: bool = False,
    condition: Condition | None = None,
    skill_directory: Path = BUNDLED_SKILLS,
    skill_id: str = SKILL_ID,
    distill_episode: str | None = None,
    verify_draft: str | None = None,
) -> None:
    if sum((preflight, verify_draft is not None, distill_episode is not None)) > 1:
        raise ValueError("Choose one of preflight, verify-draft or distill-episode")
    if condition == "executor" or verify_draft is not None:
        check_simulator_profile(ur5e_profile)
    work_directory.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(work_directory / "episodes.sqlite3")
    registry = SkillRegistry(skill_directory)
    if verify_draft is not None:
        await verify_camera_program(
            registry, verify_draft, station_binary, ur5e_profile, store
        )
        return
    if distill_episode is not None:
        await distill_camera_episode(
            distill_episode, store, registry, work_directory, cap_usd
        )
        return
    executable = (
        ExecutionSkill(registry.load(skill_id, embodiment="ur5e"), registry)
        if condition == "executor"
        else None
    )
    if preflight:
        for seed in SEEDS:
            result, _ = await trial(
                station_binary,
                ur5e_profile,
                seed,
                condition or "raw",
                store,
                None,
                max_turns,
                executable,
            )
            if condition == "executor" and result["success"] is not True:
                raise RuntimeError(
                    f"Executable skill failed preflight on seed {seed}: {result}"
                )
            print(json.dumps(result), flush=True)
        return
    load_environment()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for the paid comparison")
    results = work_directory / "results.jsonl"
    if results.exists():
        raise FileExistsError("Use a fresh work directory for this comparison")
    async with AsyncOpenAI() as client:
        budget = BudgetedResponses(
            client, database=work_directory / "spend.sqlite3", cap_usd=cap_usd
        )

        async def record(seed: int, condition: Condition) -> None:
            result, _ = await trial(
                station_binary,
                ur5e_profile,
                seed,
                condition,
                store,
                budget,
                max_turns,
                executable,
            )
            report_event(results, result)

        if condition is not None:
            for seed in SEEDS:
                await record(seed, condition)
            return
        for index, seed in enumerate(SEEDS):
            variants = (
                CONDITIONS[index % len(CONDITIONS) :]
                + CONDITIONS[: index % len(CONDITIONS)]
            )
            async with asyncio.TaskGroup() as group:
                for condition in variants:
                    group.create_task(record(seed, condition))


if __name__ == "__main__":
    command_line()
