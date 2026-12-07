import asyncio
import json
import math
import sqlite3
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from typing import Literal

import cyclopts
import yaml
from benchmark import Score
from benchmark_budget import BudgetedResponses
from evaluate_procedural import (
    Evaluation,
    metrics,
    read_events,
    report_event,
    summarize,
)
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, TypeAdapter
from replay_so101_skill import drive as drive_so101

from hebbian_rua.client.contract.station_api import (
    GraspOrientation,
    NamedApproach,
    PoseProjection,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.llm.robot_tools import CallWrapper, CapturedObservation
from hebbian_rua.client.llm.types import (
    RobotObservation,
    RobotToolCall,
    RobotToolResult,
    RobotToolSpec,
)
from hebbian_rua.client.station_client import StationClient
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import ReplayRejected, SkillPackage, SkillRegistry
from hebbian_rua.skills.distillation import recovered
from hebbian_rua.skills.package import EmbodimentOverride

SEEDS = (20, 21, 22, 23, 24)
REGRESSION_SEEDS = tuple(range(10, 20))
SKILL_ID = "pick_and_place_obstacle"
INSTRUCTIONS = (
    "Control the simulated arm with the RUA tools and the current simulator measurements. "
    "Verify that the block actually lifts before transferring it. Check obstacle clearance and "
    "recover from fresh observations when an attempt fails. Stop once the block is placed."
)
PLACEMENT_INSTRUCTIONS = (
    INSTRUCTIONS
    + " Load the verified task skill, then call execute_skill_placement on its "
    "own. It checks the grasp from live measurements and continues while the jaws "
    "still hold the block. If skill use ends, recover with the standard station tools."
)
command_line = cyclopts.App(
    help="Compare raw control, zero-shot transfer, and a replay-qualified UR5e override."
)


def install_base(evaluation: Evaluation, source_run: Path) -> None:
    old = read_events(source_run / "results.jsonl")
    original = next(
        str(row["verified_skill"]) for row in old if "verified_skill" in row
    )
    package = SkillRegistry(source_run / "skills").load(original)
    base = package.model_copy(
        update={
            "manifest": package.manifest.model_copy(update={"id": SKILL_ID}),
        }
    )
    packaged = SkillRegistry(Path(__file__).parent / "skills")
    if packaged.load(SKILL_ID, embodiment="so101") != base:
        raise ValueError(
            "The packaged canonical skill must match the benchmark's SO-101 v2"
        )
    if SKILL_ID not in evaluation.registry.catalog():
        draft = evaluation.registry.save_draft(base)
        output = evaluation.registry.directory / "verified" / SKILL_ID
        output.parent.mkdir(parents=True, exist_ok=True)
        # INVARIANT: The source is already verified on SO-101; only its catalog ID changes.
        draft.rename(output)
    if evaluation.registry.load(SKILL_ID) != base:
        raise ValueError(
            "The canonical procedure differs from the frozen SO-101 v2 skill"
        )
    relative = Path("verified") / SKILL_ID / "embodiments" / "so101.yaml"
    attachment = packaged.directory / relative
    destination = evaluation.registry.directory / relative
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(attachment.read_bytes())
    if evaluation.registry.load(SKILL_ID, embodiment="so101") != base:
        raise ValueError("The SO-101 embodiment differs from the frozen v2 skill")


async def held_out(
    evaluation: Evaluation,
    results: Path,
    variants: tuple[str, ...],
) -> None:
    done = {(row.get("variant"), row.get("seed")) for row in read_events(results)}

    async def run(seed: int, variant: str) -> None:
        actor_tools = None
        if variant == "v3":
            ref = (
                evaluation.registry.directory
                / "verified"
                / SKILL_ID
                / "embodiments"
                / "ur5e.yaml"
            )
            patch = EmbodimentOverride.model_validate(
                yaml.safe_load(ref.read_text(encoding="utf-8"))
            )
            actor_tools = placement_tools(evaluation.registry, patch)
        trial = await evaluation.trial(
            seed,
            use_skill=variant != "raw",
            embodiment="ur5e" if variant == "v3" else None,
            record_bailout=variant == "v2",
            instructions=PLACEMENT_INSTRUCTIONS if variant == "v3" else INSTRUCTIONS,
            trace=True,
            actor_tools=actor_tools,
        )
        assert trial.episode is not None
        trace = evaluation.store.trace(trial.episode)
        tags = Counter(tag for step in trace.steps for tag in step.failure_tags)
        tags["collision"] += trial.score.obstacle_contacts
        row = {
            "variant": variant,
            "seed": seed,
            "episode": trial.episode,
            "failure_tags": dict(tags),
            **metrics([trial]),
        }
        if trial.bailout_snapshot is not None:
            snapshot = results.parent / f"bailout-{seed}-{trial.episode}.json"
            snapshot.write_text(
                trial.bailout_snapshot.model_dump_json(), encoding="utf-8"
            )
            row["snapshot"] = snapshot.name
        report_event(results, row)

    with evaluation.budget.phase("runtime"):
        for seed in SEEDS:
            async with asyncio.TaskGroup() as group:
                for variant in variants:
                    if (variant, seed) not in done:
                        group.create_task(run(seed, variant))


async def recovery_evidence(
    evaluation: Evaluation,
    origin: dict[str, object],
    results: Path,
) -> list[str]:
    source = str(origin["episode"])
    seed = int(str(origin["seed"]))
    snapshot = results.parent / str(origin["snapshot"])
    previous = {
        int(str(row["attempt"])): row
        for row in read_events(results)
        if row.get("event") == "twin_trial" and row.get("origin") == source
    }

    async def try_one(number: int) -> None:
        prompt = (
            "Reassess reachable positions and yaw from the live state. Try a fresh grasp approach."
            if number % 2 == 0
            else "If the live grasp is sound, route above the obstacle. Otherwise realign and test lift."
        )
        if number >= 5:
            # WHY: Earlier trials verified a grasp at low height, then lost it during transfer.
            prompt = (
                "This recovery follows an actual obstacle contact on a low crossover. "
                "Use live object and jaw observations. After grasping, preview and try a vertical lift "
                "to at least 130 mm before crossing the obstacle. Verify grasp at the top, keep the "
                "tool yaw and height stable during lateral transfer, and use conservative speeds. "
                "If the waypoint is limited, find a side detour; keep decisions grounded in live previews. "
                + (
                    "Try rotating the jaw closing line parallel to the obstacle edge before regrasping. "
                    if number % 2 == 0
                    else "Prefer keeping the current down-facing wrist orientation if its path is clear. "
                )
                + "Lower only after reaching the tray side."
            )
        trial = await evaluation.trial(
            seed,
            model="gpt-6-luna",
            recovery_source=source,
            initial_state=snapshot,
            instructions=INSTRUCTIONS + " " + prompt,
        )
        assert trial.episode is not None
        row = {
            "event": "twin_trial",
            "seed": seed,
            "origin": source,
            "attempt": number,
            "episode": trial.episode,
            "recovery_confirmed": recovered(evaluation.store.trace(trial.episode)),
            **metrics([trial]),
        }
        previous[number] = row
        report_event(results, row)

    with evaluation.budget.phase("twin"):
        for start in (1, 3, 5):
            async with asyncio.TaskGroup() as group:
                for number in (start, start + 1):
                    if number not in previous:
                        group.create_task(try_one(number))
            successes = [
                str(previous[n]["episode"])
                for n in (start, start + 1)
                if previous[n].get("recovery_confirmed") is True
            ]
            if successes:
                return successes
    return []


class RecoveryPath(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    approach_mm: list[FiniteFloat] = Field(min_length=3, max_length=3)
    grasp_mm: list[FiniteFloat] = Field(min_length=3, max_length=3)
    lift_mm: list[FiniteFloat] = Field(min_length=3, max_length=3)
    crossover_mm: list[FiniteFloat] = Field(min_length=3, max_length=3)
    release_mm: list[FiniteFloat] = Field(min_length=3, max_length=3)
    yaw_degrees: FiniteFloat = Field(ge=-180, le=180)


class CandidatePaths(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paths: list[RecoveryPath] = Field(min_length=2, max_length=4)


async def execute_path(
    session: EpisodeRobotTools,
    read: Callable[[], Score],
    path: RecoveryPath,
    *,
    call_id: str = "candidate",
) -> RobotToolResult:
    def pose(position: list[float]) -> dict[str, object]:
        return {
            "goal": {
                "position_mm": position,
                "orientation": {
                    "approach": "down",
                    "jaw_yaw_degrees": path.yaw_degrees,
                },
            },
            "max_joint_speed_degrees_per_second": 24.0,
        }

    stages: list[list[dict[str, object]]] = [
        [
            pose(path.approach_mm),
            {"gripper_opening": 0.65},
            pose(path.grasp_mm),
            {"gripper_opening": 0.0},
        ],
        [pose(path.lift_mm)],
        [pose(path.crossover_mm), pose(path.release_mm), {"gripper_opening": 1.0}],
    ]
    result = None
    for number, steps in enumerate(stages):
        observed = await session.observe()
        [result] = await session.execute(
            [RobotToolCall(f"{call_id}-{number}", "action_sequence", {"steps": steps})],
            expected_revisions=observed.revisions,
        )
        scene = read()
        if (
            result.halt
            or result.interrupted
            or result.is_error
            or scene.obstacle_contacts
            or session.bailout is not None
        ):
            return result
        if number < 2 and scene.observations.get("grasped") is not True:
            return result
        if number == 1:
            block = _XYZ.validate_python(scene.observations["block_position_metres"])
            if block[2] * 1_000 < path.grasp_mm[2] + 10:
                return result
    assert result is not None
    return result


_XYZ = TypeAdapter(tuple[float, float, float])
_PLACEMENT = RobotToolSpec(
    "execute_skill_placement",
    "Run the loaded UR5e skill's pick, live grasp verification, and transfer without "
    "pausing between the grasp check and transfer. Call on its own.",
    {"type": "object", "properties": {}, "additionalProperties": False},
)


class PlacementTools:
    def __init__(
        self,
        session: EpisodeRobotTools,
        read: Callable[[], Score],
        package: SkillPackage,
        patch: EmbodimentOverride,
    ) -> None:
        self.session = session
        self.read = read
        self.package = package
        self.patch = patch

    @property
    def arm(self) -> str:
        return self.session.arm

    @property
    def station(self) -> StationClient:
        return self.session.station

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [*self.session.tools, _PLACEMENT]

    async def observe(self, note: str = "") -> RobotObservation:
        return await self.session.observe(note)

    async def capture(
        self,
        note: str = "",
        extra_lines: Sequence[str] = (),
        *,
        wait_milliseconds: int | None = None,
    ) -> CapturedObservation:
        return await self.session.capture(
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
        if not any(call.name == _PLACEMENT.name for call in calls):
            return await self.session.execute(
                calls,
                wrap,
                expected_revision=expected_revision,
                expected_revisions=expected_revisions,
            )
        if len(calls) != 1:
            error = "Call execute_skill_placement on its own"
            return [RobotToolResult(call, error, True, data=error) for call in calls]
        [call] = calls

        async def run() -> RobotToolResult:
            try:
                if call.arguments != {} or self.session.active_skill != SKILL_ID:
                    raise ValueError(
                        "Load the current skill and call with no arguments"
                    )
                current = await self.session.observe()
                if (
                    expected_revisions is not None
                    and expected_revisions != current.revisions
                ) or (
                    expected_revision is not None
                    and expected_revision != current.revisions.get(self.arm)
                ):
                    raise ValueError("Observe the current station revision and retry")
                await check_bounds(self.station, self.read, self.package, self.patch)
                scene = self.read().observations
                path = self._path(scene)
            except ValueError as error:
                return RobotToolResult(call, str(error), True, data=str(error))
            result = await execute_path(
                self.session, self.read, path, call_id=call.call_id
            )
            # WHY: The scorer requires a settled placement after the jaws open.
            await asyncio.sleep(0.5)
            score = self.read()
            data = score.model_dump(exclude={"snapshot"})
            return RobotToolResult(
                call,
                json.dumps(data),
                not score.success,
                halt=result.halt,
                interrupted=result.interrupted,
                data=data,
            )

        return [await (wrap(call, run) if wrap else run())]

    def _path(self, scene: Mapping[str, JsonValue]) -> RecoveryPath:
        resolved = self.package.compile(scene).parameters
        yaws = set(self.patch.clearance_checks.values())
        if len(yaws) != 1:
            raise ValueError("This placement tool requires a single previewed jaw yaw")

        def mm(value: object) -> list[float]:
            return [round(axis * 1_000, 2) for axis in _XYZ.validate_python(value)]

        block = mm(scene["block_position_metres"])
        clearance = mm(resolved["obstacle_clearance"])
        tray = mm(resolved["tray_approach"])
        return RecoveryPath(
            approach_mm=mm(resolved["block_approach"]),
            grasp_mm=[*block[:2], float(round(block[2]))],
            lift_mm=[*block[:2], clearance[2]],
            crossover_mm=tray,
            release_mm=mm(resolved["tray_release"]),
            yaw_degrees=next(iter(yaws)),
        )


def placement_tools(
    registry: SkillRegistry, patch: EmbodimentOverride
) -> Callable[[EpisodeRobotTools, Callable[[], Score]], PlacementTools]:
    package = registry.load(SKILL_ID, embodiment="ur5e")
    return lambda session, score: PlacementTools(session, score, package, patch)


async def search_paths(
    evaluation: Evaluation,
    origin: dict[str, object],
    results: Path,
) -> list[str]:
    source = str(origin["episode"])
    seed = int(str(origin["seed"]))
    snapshot = results.parent / str(origin["snapshot"])
    rows = read_events(results)
    proposal = next(
        (
            row["paths"]
            for row in rows
            if row.get("event") == "path_candidates" and row.get("origin") == source
        ),
        None,
    )
    previous = {
        int(str(row["attempt"])): row
        for row in rows
        if row.get("event") == "path_trial" and row.get("origin") == source
    }
    with evaluation.budget.phase("twin"):
        if proposal is None:
            trace = evaluation.store.trace(source)
            reply = await evaluation.budget.create(
                model="gpt-6-luna",
                max_output_tokens=4096,
                store=False,
                text={"format": {"type": "json_object"}},
                input=[
                    {
                        "role": "developer",
                        "content": (
                            "Propose four diverse, complete UR5e recovery paths to simulate, in JSON. Use the actual failure "
                            "snapshot and live scene from the observed trace. All positions are world XYZ in millimetres, +Z up. "
                            "In the fixture snapshot the first three qpos entries are the dropped block's XYZ in metres. "
                            "Use a centered down-facing parallel grasp, with the tool tip near the block center and clear "
                            "of the table. Explore yaw variants and slightly different grasp heights. Choose a high vertical "
                            "lift that leaves room for carried block and gripper. Keep crossover high until above the actual "
                            "tray center. Release above the tray but clear of its rim. The station will admit every move and "
                            "the twins will measure grasp, placement, and contacts. Schema: "
                            + json.dumps(CandidatePaths.model_json_schema())
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "snapshot": json.loads(
                                    snapshot.read_text(encoding="utf-8")
                                ),
                                "observed_scene": next(
                                    (
                                        step.scene_observation
                                        for step in reversed(trace.steps)
                                        if step.scene_observation
                                    ),
                                    {},
                                ),
                            }
                        ),
                    },
                ],
            )
            proposal = CandidatePaths.model_validate_json(reply.output_text).model_dump(
                mode="json"
            )["paths"]
            report_event(
                results,
                {"event": "path_candidates", "origin": source, "paths": proposal},
            )
        paths = CandidatePaths.model_validate({"paths": proposal}).paths

        async def attempt(number: int, path: RecoveryPath) -> None:
            async def drive(
                session: EpisodeRobotTools, score: Callable[[], Score]
            ) -> None:
                await execute_path(session, score, path)

            trial = await evaluation.trial(
                seed,
                recovery_source=source,
                initial_state=snapshot,
                recovery_driver=drive,
            )
            assert trial.episode is not None
            row = {
                "event": "path_trial",
                "seed": seed,
                "origin": source,
                "attempt": number,
                "episode": trial.episode,
                "recovery_confirmed": recovered(evaluation.store.trace(trial.episode)),
                **metrics([trial]),
            }
            previous[number] = row
            report_event(results, row)

        for i in range(0, len(paths), 2):
            async with asyncio.TaskGroup() as group:
                for number, path in enumerate(paths[i : i + 2], start=i + 1):
                    if number not in previous:
                        group.create_task(attempt(number, path))
    return [
        str(row["episode"])
        for row in previous.values()
        if row.get("recovery_confirmed") is True
    ]


async def propose_override(evaluation: Evaluation, episode: str) -> EmbodimentOverride:
    base = evaluation.registry.load(SKILL_ID)
    trace = evaluation.store.trace(episode)
    assert trace.recovery_source is not None
    schema = EmbodimentOverride.model_json_schema()
    with evaluation.budget.phase("distillation"):
        reply = await evaluation.budget.create(
            model="gpt-6-luna",
            max_output_tokens=3072,
            store=False,
            text={"format": {"type": "json_object"}},
            input=[
                {
                    "role": "developer",
                    "content": (
                        "Return one JSON EmbodimentOverride grounding each change in the successful UR5e twin. "
                        "Patch only geometry-specific guidance or observation-based parameter offsets. "
                        "Keep the canonical procedure and conditions as inherited. "
                        "clearance_checks maps waypoint parameter names to demonstrated down-facing jaw yaw degrees. "
                        "Include every changed position in clearance_checks. "
                        "Use exact keys from scene_observation and distinguish observations from guesses. "
                        "Do not change station limits. Schema: " + json.dumps(schema)
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "base": base.model_dump(mode="json"),
                            "trace": trace.model_dump(mode="json"),
                        }
                    ),
                },
            ],
        )
    return EmbodimentOverride.model_validate_json(reply.output_text)


async def check_bounds(
    station: StationClient,
    score: Callable[[], Score],
    package: SkillPackage,
    patch: EmbodimentOverride,
) -> None:
    compiled = package.compile(score().observations)
    arm = station.arm(await station.resolve_arm_name())
    for name, yaw in patch.clearance_checks.items():
        target = compiled.parameters[name]
        if (
            not isinstance(target, list)
            or len(target) != 3
            or not all(
                isinstance(value, int | float) and not isinstance(value, bool)
                for value in target
            )
        ):
            raise ReplayRejected(f"Preview parameter {name!r} does not resolve to XYZ")
        preview = await arm.preview_pose(
            [float(str(value)) for value in target],
            GraspOrientation(
                approach=NamedApproach.down, jaw_yaw_radians=math.radians(yaw)
            ),
        )
        if (
            not isinstance(preview, PoseProjection)
            or not isinstance(preview.outcome, ProjectedPoseOutcome)
            or not preview.outcome.within_tolerance
        ):
            raise ReplayRejected(
                f"The station refused or limited {name!r} at yaw {yaw}: {preview}"
            )


async def gate(
    ur5e: Evaluation,
    so101: Evaluation,
    origin: dict[str, object],
    patch: EmbodimentOverride,
    results: Path,
) -> bool:
    async def replay(package: SkillPackage) -> bool:
        if not await so101_regression(so101, results):
            return False

        async def prepare(station: StationClient, score: Callable[[], Score]) -> str:
            await check_bounds(station, score, package, patch)
            return "Load the verified task skill before planning the first move."

        seed = int(str(origin["seed"]))
        with TemporaryDirectory(prefix="rua-skill-replay-") as directory:
            staged = SkillRegistry(Path(directory))
            relative = Path("verified") / SKILL_ID
            copytree(ur5e.registry.directory / relative, staged.directory / relative)
            candidate = staged.directory / relative / "embodiments" / "ur5e.yaml"
            candidate.write_text(
                yaml.safe_dump(patch.model_dump(mode="json"), sort_keys=False),
                encoding="utf-8",
            )
            if staged.load(SKILL_ID, embodiment="ur5e") != package:
                raise ReplayRejected("The staged skill differs from the proposed patch")
            with ur5e.budget.phase("replay"):
                trial = await ur5e.trial(
                    seed,
                    use_skill=True,
                    embodiment="ur5e",
                    skill_registry=staged,
                    initial_state=results.parent / str(origin["snapshot"]),
                    prepare=prepare,
                    instructions=PLACEMENT_INSTRUCTIONS,
                    trace=True,
                    actor_tools=placement_tools(staged, patch),
                )
            assert trial.episode is not None
            trace = ur5e.store.trace(trial.episode)
            used_candidate = any(
                step.tool == "load_skill" and not step.is_error for step in trace.steps
            )
            passed = (
                used_candidate
                and trial.score.success
                and package.compile(
                    {**trial.score.observations, "placed": False}
                ).satisfied(trial.score.observations)
            )
            report_event(
                results,
                {
                    "event": "ur5e_failure_replay",
                    "seed": seed,
                    "episode": trial.episode,
                    "loaded_candidate": used_candidate,
                    "passed": passed,
                    **metrics([trial]),
                },
            )
            return passed

    try:
        path = await ur5e.registry.verify_embodiment(SKILL_ID, "ur5e", patch, replay)
    except ReplayRejected as error:
        report_event(results, {"event": "patch_rejected", "reason": str(error)})
        return False
    report_event(
        results,
        {"event": "patch_verified", "path": path.name, "training_seed": origin["seed"]},
    )
    return True


async def so101_regression(evaluation: Evaluation, results: Path) -> bool:
    package = evaluation.registry.load(SKILL_ID, embodiment="so101")
    if package != evaluation.registry.load(SKILL_ID):
        raise ReplayRejected("SO-101 must resolve to the frozen canonical skill")
    seen: dict[int, bool] = {}

    async def drive(session: EpisodeRobotTools, score: Callable[[], Score]) -> None:
        await drive_so101(session, score, package)

    async def run(seed: int) -> None:
        trial = await evaluation.trial(
            seed, use_skill=True, embodiment="so101", recovery_driver=drive
        )
        assert trial.episode is not None
        passed = trial.score.success and package.compile(
            {**trial.score.observations, "placed": False}
        ).satisfied(trial.score.observations)
        seen[seed] = passed
        report_event(
            results,
            {
                "event": "so101_closed_loop",
                "seed": seed,
                "episode": trial.episode,
                "passed": passed,
                **metrics([trial]),
            },
        )

    for i in range(0, len(REGRESSION_SEEDS), 2):
        async with asyncio.TaskGroup() as group:
            for seed in REGRESSION_SEEDS[i : i + 2]:
                group.create_task(run(seed))
    return set(seen) == set(REGRESSION_SEEDS) and all(seen.values())


async def adapt(ur5e: Evaluation, so101: Evaluation, results: Path) -> bool:
    rows = read_events(results)
    if any(row.get("event") == "patch_verified" for row in rows):
        return True
    eligible = sorted(
        (row for row in rows if row.get("variant") == "v2" and row.get("snapshot")),
        key=lambda row: (int(str(row["successes"])), int(str(row["seed"]))),
    )
    if not eligible:
        report_event(results, {"event": "no_ur5e_bailout"})
        eligible = await contact_qualification(ur5e, results)
    for origin in eligible:
        evidence = await recovery_evidence(ur5e, origin, results)
        if not evidence:
            try:
                evidence = await search_paths(ur5e, origin, results)
            except ValueError as error:
                report_event(
                    results,
                    {
                        "event": "path_candidate_invalid",
                        "seed": origin["seed"],
                        "reason": str(error),
                    },
                )
        for episode in evidence:
            try:
                patch = await propose_override(ur5e, episode)
                patch.apply(ur5e.registry.load(SKILL_ID))
            except ValueError as error:
                report_event(
                    results,
                    {
                        "event": "patch_invalid",
                        "episode": episode,
                        "reason": str(error),
                    },
                )
                continue
            draft = evaluation_draft_path(ur5e.registry, episode)
            data = patch.model_dump(mode="json")
            draft.parent.mkdir(parents=True, exist_ok=True)
            draft.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            report_event(
                results,
                {
                    "event": "patch_draft",
                    "episode": episode,
                    "override": data,
                },
            )
            if await gate(ur5e, so101, origin, patch, results):
                return True
    return False


def evaluation_draft_path(registry: SkillRegistry, episode: str) -> Path:
    return (
        registry.directory
        / "drafts"
        / SKILL_ID
        / "embodiments"
        / f"ur5e-{episode}.yaml"
    )


async def contact_qualification(
    evaluation: Evaluation, results: Path
) -> list[dict[str, object]]:
    rows = read_events(results)
    saved = [
        row
        for row in rows
        if row.get("event") == "contact_qualification" and row.get("snapshot")
    ]
    if saved:
        return saved
    proven = read_events(results.parent / "qualification-oracle.jsonl")
    options = [
        int(str(row["seed"]))
        for row in proven
        if row.get("seed") not in SEEDS
        and row.get("success") is True
        and row.get("api_cost_usd") == 0
        and row.get("obstacle_contacts") == 0
    ]
    with evaluation.budget.phase("qualification"):
        for seed in options:
            trial = await evaluation.trial(
                seed,
                use_skill=True,
                record_bailout=True,
                contact_qualification=True,
                instructions=INSTRUCTIONS,
                trace=True,
            )
            assert trial.episode is not None
            row = {
                "event": "contact_qualification",
                "seed": seed,
                "episode": trial.episode,
                **metrics([trial]),
            }
            if trial.bailout_snapshot is not None:
                snapshot = results.parent / f"qualification-{seed}-{trial.episode}.json"
                snapshot.write_text(
                    trial.bailout_snapshot.model_dump_json(), encoding="utf-8"
                )
                row["snapshot"] = snapshot.name
            report_event(results, row)
            if trial.bailout_snapshot is not None:
                saved.append(row)
    return saved


def report_summary(results: Path, budget: BudgetedResponses) -> None:
    rows = read_events(results)
    sides = {}
    for name in ("raw", "v2", "v3"):
        trials = [row for row in rows if row.get("variant") == name]
        if trials:
            sides[name] = summarize(trials)
            tags: Counter[str] = Counter()
            for row in trials:
                reported = row.get("failure_tags")
                if isinstance(reported, dict):
                    tags.update(reported)
            sides[name]["failure_tags"] = dict(tags)
    costs = budget.costs()
    build = sum(
        (amount for key, amount in costs.items() if key != "runtime"), Decimal(0)
    )
    break_even: dict[str, int | None] = {}
    if "v3" in sides and sides["v3"]["episodes"] == len(SEEDS):
        patched = sides["v3"]
        episodes = int(str(patched["episodes"]))
        rate = Fraction(int(str(patched["successes"])), episodes)
        each = Fraction(str(patched["total_cost_usd"])) / episodes
        for reference in ("raw", "v2"):
            baseline = sides[reference]
            successes = int(str(baseline["successes"]))
            saved = (
                rate * Fraction(str(baseline["total_cost_usd"])) / successes - each
                if successes
                else Fraction(0)
            )
            break_even[reference] = (
                math.ceil(Fraction(build) / saved) if saved > 0 else None
            )
    report_event(
        results,
        {
            "summary": sides,
            "phase_cost_usd": {phase: str(amount) for phase, amount in costs.items()},
            "build_cost_usd": str(build),
            "break_even_runs": break_even,
        },
    )


@command_line.default
async def main(
    *,
    station_binary: Path,
    profile: Path,
    source_run: Path,
    workspace: Path,
    phase: Literal["all", "baselines", "patch", "so101"] = "all",
    ur5e_draft: Path | None = None,
) -> None:
    oracle = read_events(workspace / "oracle.jsonl")
    if not set(SEEDS) <= {
        row["seed"]
        for row in oracle
        if row.get("success") is True
        and row.get("obstacle_contacts") == 0
        and row.get("api_cost_usd") == 0
    }:
        raise ValueError(
            "A clean zero-cost oracle result is required for every UR5e layout"
        )
    if phase != "so101":
        load_environment()
    results = workspace / "comparison.jsonl"
    with closing(
        sqlite3.connect(workspace / "benchmark-lock.sqlite3", timeout=0)
    ) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        offline = phase == "so101"
        async with AsyncOpenAI(
            base_url="http://127.0.0.1:1" if offline else "https://api.openai.com/v1",
            api_key="local-replay" if offline else None,
        ) as client:
            budget = BudgetedResponses(
                client,
                ledger=workspace / "spend.jsonl",
                database=workspace / "api-spend.sqlite3",
                flex_luna=True,
                cap_usd=None,
            )
            ur5e = Evaluation(
                station_binary,
                workspace,
                budget,
                18,
                skill_id=SKILL_ID,
                profile=profile,
            )
            so101 = Evaluation(station_binary, workspace, budget, 18, skill_id=SKILL_ID)
            install_base(ur5e, source_run)
            try:
                if phase == "so101":
                    if not await so101_regression(so101, results):
                        raise ReplayRejected("SO-101 closed-loop replay failed")
                    return
                if phase in {"all", "baselines"}:
                    await held_out(ur5e, results, ("raw", "v2"))
                if phase in {"all", "patch"}:
                    if ur5e_draft is None:
                        verified = await adapt(ur5e, so101, results)
                    else:
                        patch = EmbodimentOverride.model_validate(
                            yaml.safe_load(ur5e_draft.read_text(encoding="utf-8"))
                        )
                        origin = next(
                            row
                            for row in read_events(results)
                            if row.get("event") == "contact_qualification"
                            and row.get("seed") == 25
                            and row.get("snapshot")
                        )
                        installed = ur5e.registry.load(SKILL_ID, embodiment="ur5e")
                        verified = installed == patch.apply(
                            ur5e.registry.load(SKILL_ID)
                        ) and any(
                            row.get("event") == "patch_verified"
                            and row.get("training_seed") == 25
                            for row in read_events(results)
                        )
                        if not verified:
                            verified = await gate(ur5e, so101, origin, patch, results)
                    if verified:
                        await held_out(ur5e, results, ("v3",))
            finally:
                report_summary(results, budget)


if __name__ == "__main__":
    command_line()
