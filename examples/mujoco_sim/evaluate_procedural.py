import asyncio
import json
import os
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from shutil import copytree
from typing import Annotated, Literal

import cyclopts
from benchmark import PICK_PLACE_PROFILE, Score, score_episode
from benchmark_budget import BudgetedResponses
from openai import AsyncOpenAI
from openai.types.responses import ResponseInputItemParam
from pick_place import BLOCK_HALF_SIZE, PickPlaceLayout, TwinSnapshot

from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.llm.hybrid import HybridEscalationRunner, run_responses
from hebbian_rua.client.llm.robot_tools import (
    RobotTools,
    RobotToolSession,
)
from hebbian_rua.client.llm.types import RobotToolCall
from hebbian_rua.client.station_client import StationClient
from hebbian_rua.memory import MemoryStore
from hebbian_rua.memory.models import CommandEvidence
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import (
    CompiledSkill,
    ReplayCase,
    ReplayRejected,
    ReplayResult,
    SkillRegistry,
)
from hebbian_rua.skills.distillation import DistillationWorker
from hebbian_rua.skills.openai import DistillationRejected, developer_context, distiller

type Actor = Literal["gpt-6.2-sol", "gpt-6-luna", "hybrid"]

TASK = "Pick up the orange block and leave it inside the blue tray. Avoid the yellow obstacle."
INSTRUCTIONS = (
    "You control a simulated SO-101 via the RUA tools. Use the robot context and the most recent "
    "simulator object observations. Work in small steps, observe after errors, and stop when done. "
    "An accepted command or a closed gripper alone does not prove a grasp or placement."
)
command_line = cyclopts.App(
    help="Compare procedural skills with the raw RUA loop on matched MuJoCo seeds."
)


@dataclass(frozen=True)
class Trial:
    score: Score
    turns: int
    cost: Decimal
    bailouts: int = 0
    turn_exhausted: bool = False
    escalations: int = 0
    episode: str | None = None
    bailout_snapshot: TwinSnapshot | None = None


def grasp_verifier(
    read_score: Callable[[], Score],
) -> Callable[[Sequence[CommandEvidence]], bool | None]:
    pending = False

    def verify(commands: Sequence[CommandEvidence]) -> bool | None:
        nonlocal pending
        for command in commands:
            target = command.gripper_target_radians
            if target is not None:
                pending = target <= 0.2 and command.outcome in {
                    "completed",
                    "stopped_short",
                }
        if not pending:
            return None
        scene = read_score().observations
        if scene.get("grasped") is False:
            pending = False
            return False
        position = scene.get("block_position_metres")
        if (
            scene.get("grasped") is True
            and isinstance(position, list)
            and len(position) == 3
            and isinstance(position[2], int | float)
            and position[2] >= BLOCK_HALF_SIZE[2] + 0.01
        ):
            pending = False
            return True
        return None

    return verify


async def exercise_grasp_bailout(session: EpisodeRobotTools, skill_id: str) -> None:
    # WHY: Qualification uses real misses on a separate scene without choosing held-out poses.
    for index, (tool, arguments) in enumerate(
        (
            ("load_skill", {"id": skill_id}),
            (
                "action_sequence",
                {
                    "steps": [
                        {
                            "goal": {
                                "position_mm": [205, -75, 65],
                                "orientation": {
                                    "approach": "down",
                                    "jaw_yaw_degrees": 90,
                                },
                            }
                        },
                        {"gripper_opening": 0},
                    ]
                },
            ),
            (
                "action_sequence",
                {"steps": [{"gripper_opening": 1}, {"gripper_opening": 0}]},
            ),
        )
    ):
        observed = await session.observe()
        [result] = await session.execute(
            [RobotToolCall(f"qualification-{index}", tool, arguments)],
            expected_revisions=observed.revisions,
        )
        if result.halt or result.interrupted or result.is_error:
            raise RuntimeError(f"Refinement qualification failed: {result.text}")
    if session.bailout is None:
        raise RuntimeError("The simulated grasp misses did not trigger bailout")


async def run_model(
    robot: RobotToolSession,
    budget: BudgetedResponses,
    read_score: Callable[[], Score],
    context: str,
    max_turns: int,
    model: Actor,
    instructions: str = INSTRUCTIONS,
    stop_after_observation: Callable[[], bool] | None = None,
) -> tuple[int, Decimal, int]:
    history: list[ResponseInputItemParam] = [
        developer_context(instructions, context),
        {"role": "user", "content": TASK},
    ]

    def scene_context() -> str | None:
        scene = read_score()
        if scene.placed or (
            stop_after_observation is not None and stop_after_observation()
        ):
            return None
        return "Simulator observations in metres: " + json.dumps(scene.observations)

    if model == "hybrid":
        if not isinstance(robot, EpisodeRobotTools):
            raise ValueError("The hybrid actor requires an episode skill session")
        receipts = await HybridEscalationRunner(budget.create).run(
            robot,
            history,
            context=scene_context,
            max_turns=max_turns,
        )
    else:
        receipts = await run_responses(
            robot,
            budget.create,
            history,
            context=scene_context,
            max_turns=max_turns,
            actor=lambda: model,
        )
    cost = Decimal(0)
    for turn in receipts:
        if turn.response.usage is None:
            raise RuntimeError("The budgeted response did not include a receipt")
        cost += budget.response_cost(turn.model, turn.response)
    escalations = int(
        model == "hybrid" and any(turn.model == "gpt-6.2-sol" for turn in receipts)
    )
    return len(receipts), cost, escalations


class Evaluation:
    def __init__(
        self,
        station: Path,
        workspace: Path,
        budget: BudgetedResponses,
        max_turns: int,
        skill_id: str | None = None,
        profile: Path = PICK_PLACE_PROFILE,
    ) -> None:
        self.station = station
        self.budget = budget
        self.max_turns = max_turns
        self.skill_id = skill_id
        self.profile = profile
        self.store = MemoryStore(workspace / "memory.sqlite3")
        self.registry = SkillRegistry(workspace / "skills")
        self.worker = DistillationWorker(
            self.store,
            self.registry,
            distiller(budget.client, request=budget.create, skills=self.registry),
        )

    async def trial(
        self,
        seed: int,
        *,
        use_skill: bool = False,
        candidate: CompiledSkill | None = None,
        model: Actor = "gpt-6.2-sol",
        qualification: bool = False,
        recovery_source: str | None = None,
        initial_state: Path | None = None,
        instructions: str = INSTRUCTIONS,
        embodiment: str | None = None,
        record_bailout: bool = False,
        trace: bool = False,
        prepare: Callable[[StationClient, Callable[[], Score]], Awaitable[str]]
        | None = None,
        contact_qualification: bool = False,
        skill_registry: SkillRegistry | None = None,
        actor_tools: Callable[
            [EpisodeRobotTools, Callable[[], Score]], RobotToolSession
        ]
        | None = None,
        recovery_driver: Callable[
            [EpisodeRobotTools, Callable[[], Score]], Awaitable[None]
        ]
        | None = None,
    ) -> Trial:
        session: EpisodeRobotTools | None = None
        actor_turns = 0
        bailout_snapshot: TwinSnapshot | None = None
        escalations = 0
        cost = Decimal(0)

        async def run(
            station: StationClient,
            _layout: PickPlaceLayout,
            read_score: Callable[[], Score],
        ) -> None:
            nonlocal session, actor_turns, cost, escalations, bailout_snapshot
            arm = station.arm(await station.resolve_arm_name())
            async with station.holding_lease("MuJoCo model benchmark") as lease:
                if (await arm.state()).mode != ArmMode.holding:
                    enabled = await arm.enable()
                    if not enabled.completed:
                        raise RuntimeError(
                            f"Could not enable the simulated arm: {enabled.outcome}"
                        )
                base = RobotTools(station, lease, arm.name)
                context = json.dumps(await base.context(), ensure_ascii=False)
                robot: RobotToolSession = base
                if trace or use_skill or recovery_source is not None:
                    session = EpisodeRobotTools(
                        base,
                        self.store,
                        task=TASK,
                        workspace="mujoco-pick-place",
                        skills=(skill_registry or self.registry) if use_skill else None,
                        interpret_observation=lambda _observation: (
                            read_score().observations
                        ),
                        verify_grasp=grasp_verifier(read_score),
                        skill_id=self.skill_id,
                        recovery_source=recovery_source,
                        embodiment=embodiment,
                        obstacle_contacts=lambda: read_score().obstacle_contacts,
                    )
                    robot = actor_tools(session, read_score) if actor_tools else session
                    if use_skill:
                        context += "\n" + session.reusable_context()
                if candidate is not None:
                    context += "\nAdvisory candidate procedure:\n" + candidate.procedure
                    context += "\nBindings: " + json.dumps(candidate.parameters)
                if qualification:
                    if session is None or self.skill_id is None:
                        raise ValueError(
                            "Refinement requires an existing verified skill"
                        )
                    await exercise_grasp_bailout(session, self.skill_id)
                if prepare is not None:
                    context += "\n" + await prepare(station, read_score)
                if recovery_driver is not None:
                    if session is None:
                        raise ValueError(
                            "A candidate recovery requires an episode trace"
                        )
                    await recovery_driver(session, read_score)
                    return

                def observed_score() -> Score:
                    nonlocal bailout_snapshot
                    scene = read_score()
                    if (
                        record_bailout
                        and bailout_snapshot is None
                        and session is not None
                        and session.bailout is not None
                    ):
                        bailout_snapshot = scene.snapshot
                    return scene

                actor_turns, cost, escalations = await run_model(
                    robot,
                    self.budget,
                    observed_score,
                    context,
                    self.max_turns,
                    model,
                    instructions,
                    (lambda: bailout_snapshot is not None)
                    if contact_qualification
                    else None,
                )
                observed_score()

        score = await score_episode(
            self.station,
            seed,
            run,
            capture_state=qualification or record_bailout,
            initial_state=initial_state,
            profile=self.profile,
        )
        if session is not None:
            await session.finish(success=score.success)
        return Trial(
            score,
            actor_turns,
            cost,
            int(session is not None and session.bailout is not None),
            not score.placed and actor_turns == self.max_turns,
            escalations,
            session.episode if session is not None else None,
            bailout_snapshot,
        )

    async def verify(self, draft: str, seeds: tuple[int, ...]) -> None:
        async def replay(case: ReplayCase, skill: CompiledSkill) -> ReplayResult:
            result = await self.trial(int(case.id), candidate=skill)
            score = result.score
            return ReplayResult(
                score.observations, score.success, score.obstacle_contacts
            )

        cases = []
        for seed in seeds:
            layout = PickPlaceLayout.seeded(seed)
            cases.append(
                ReplayCase(
                    str(seed),
                    layout.observations(
                        [*layout.block, BLOCK_HALF_SIZE[2]], placed=False
                    )
                    | {"grasped": False},
                )
            )
        await self.registry.verify(draft, cases, replay)


def metrics(trials: list[Trial]) -> dict[str, object]:
    successes = sum(trial.score.success for trial in trials)
    cost = sum((trial.cost for trial in trials), start=Decimal(0))
    return {
        "episodes": len(trials),
        "successes": successes,
        "success_rate": successes / len(trials),
        "obstacle_contacts": sum(trial.score.obstacle_contacts for trial in trials),
        "turns": sum(trial.turns for trial in trials),
        "avg_turns": sum(trial.turns for trial in trials) / len(trials),
        "skill_bailouts": sum(trial.bailouts for trial in trials),
        "escalations": sum(trial.escalations for trial in trials),
        "turn_exhausted": sum(trial.turn_exhausted for trial in trials),
        "total_cost_usd": str(cost),
        "cost_per_success": str(cost / successes) if successes else None,
    }


def report_event(ledger: Path, event: dict[str, object]) -> None:
    line = json.dumps(event)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(line, flush=True)


CONDITIONS: tuple[tuple[str, Actor, bool], ...] = (
    ("sol_raw", "gpt-6.2-sol", False),
    ("sol_skill", "gpt-6.2-sol", True),
    ("luna_raw", "gpt-6-luna", False),
    ("luna_skill", "gpt-6-luna", True),
)


def read_events(ledger: Path) -> list[dict[str, object]]:
    if not ledger.exists():
        return []
    return [
        json.loads(line) for line in ledger.read_text(encoding="utf-8-sig").splitlines()
    ]


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    successes = sum(int(str(row["successes"])) for row in rows)
    cost = sum((Decimal(str(row["total_cost_usd"])) for row in rows), Decimal(0))
    turns = sum(int(str(row["turns"])) for row in rows)
    return {
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
        "obstacle_contacts": sum(int(str(row["obstacle_contacts"])) for row in rows),
        "skill_bailouts": sum(int(str(row["skill_bailouts"])) for row in rows),
        "escalations": sum(int(str(row.get("escalations", 0))) for row in rows),
        "turn_exhausted": sum(int(str(row["turn_exhausted"])) for row in rows),
        "avg_turns": turns / len(rows),
        "total_cost_usd": str(cost),
        "cost_per_success": str(cost / successes) if successes else None,
    }


async def compare(
    evaluation: Evaluation, held_out: tuple[int, ...], ledger: Path
) -> None:
    variants = {name for name, _, _ in CONDITIONS}
    completed = {
        (row["variant"], row["seed"]): row
        for row in read_events(ledger)
        if isinstance(row.get("variant"), str) and row["variant"] in variants
    }

    async def run(name: str, model: Actor, use_skill: bool, seed: int) -> None:
        trial = await evaluation.trial(seed, model=model, use_skill=use_skill)
        row = {"variant": name, "seed": seed, **metrics([trial])}
        report_event(ledger, row)
        completed[name, seed] = row

    for index, seed in enumerate(held_out):
        offset = index % len(CONDITIONS)
        order = (*CONDITIONS[offset:], *CONDITIONS[:offset])
        for pair in (order[:2], order[2:]):
            async with asyncio.TaskGroup() as trials:
                for name, model, use_skill in pair:
                    if (name, seed) not in completed:
                        trials.create_task(run(name, model, use_skill, seed))
    report_event(
        ledger,
        {
            name: summarize([completed[name, seed] for seed in held_out])
            for name, _, _ in CONDITIONS
        },
    )


async def qualify(
    evaluation: Evaluation,
    baseline: Path,
    train: tuple[int, ...],
    replay: tuple[int, ...],
    events: Path,
    *,
    all_seeds: bool = False,
) -> str:
    parent = baseline.name
    evaluation.skill_id = parent
    destination = evaluation.registry.directory / "verified" / parent
    if not destination.exists():
        copytree(baseline, destination)
    if evaluation.registry.load(parent).manifest.version != 1:
        raise ValueError("Supply the replay-verified v1 skill from the pilot")
    winner = None
    for seed in train:
        verified = await qualify_seed(evaluation, seed, replay, events)
        if verified is not None:
            winner = winner or verified
            if not all_seeds:
                break
    if winner is None:
        raise RuntimeError("No v2 draft passed replay on the qualification split")
    report_event(events, {"verified_skill": winner, "version": 2})
    return winner


RECOVERY_APPROACHES = (
    "Resume from the current grasp if it is verified. Otherwise reobserve, align the jaws, "
    "and confirm the block actually lifts before carrying it.",
    "Use a fresh approach if the recorded grasp slipped. Look at the actual block position "
    "and the arm's reachable poses. Verify grip and obstacle clearance before transfer.",
    "Reassess the grasp geometry and choose a different feasible approach if earlier attempts "
    "could not lift the block. Use station previews and the latest scene data.",
    "If you already hold the block, choose a clear transfer route. Otherwise carefully "
    "reacquire it from its current pose and verify with a small test lift.",
)


async def qualify_seed(
    evaluation: Evaluation,
    seed: int,
    replay: tuple[int, ...],
    events: Path,
) -> str | None:
    previous = [row for row in read_events(events) if row.get("seed") == seed]
    verified = next(
        (row["skill"] for row in previous if row.get("event") == "twin_verified"), None
    )
    if verified is not None:
        return str(verified)
    origin = next(
        (row for row in previous if row.get("event") == "qualification_source"), None
    )
    if origin is None:
        failed = await evaluation.trial(seed, use_skill=True, qualification=True)
        assert failed.episode is not None
        origin = {
            "event": "qualification_source",
            "seed": seed,
            "episode": failed.episode,
            **metrics([failed]),
        }
        if not failed.score.success:
            if failed.score.snapshot is None:
                raise RuntimeError(
                    "The failed qualification did not record a simulator snapshot"
                )
            snapshot = events.parent / f"seed-{seed}-{failed.episode}.snapshot.json"
            snapshot.write_text(
                failed.score.snapshot.model_dump_json(), encoding="utf-8"
            )
            origin["snapshot"] = snapshot.name
        report_event(events, origin)
    episode = str(origin["episode"])
    if origin["successes"] == 1:
        return await verify_recovery(
            evaluation, episode, seed, replay, events, mode="direct"
        )
    if origin["skill_bailouts"] != 1:
        raise RuntimeError("The recorded failure did not have a skill bailout")
    snapshot = events.parent / str(origin["snapshot"])
    return await search_twins(evaluation, seed, episode, snapshot, replay, events)


async def search_twins(
    evaluation: Evaluation,
    seed: int,
    source: str,
    snapshot: Path,
    replay: tuple[int, ...],
    events: Path,
) -> str | None:
    outcomes = {
        int(str(row["attempt"])): row
        for row in read_events(events)
        if row.get("event") == "twin_attempt" and row.get("source") == source
    }

    async def attempt(index: int) -> None:
        trial = await evaluation.trial(
            seed,
            recovery_source=source,
            initial_state=snapshot,
            instructions=INSTRUCTIONS + " " + RECOVERY_APPROACHES[index],
        )
        row = {
            "event": "twin_attempt",
            "seed": seed,
            "source": source,
            "attempt": index + 1,
            "episode": trial.episode,
            **metrics([trial]),
        }
        report_event(events, row)
        outcomes[index + 1] = row

    for start in range(0, len(RECOVERY_APPROACHES), 2):
        async with asyncio.TaskGroup() as group:
            for index in range(start, start + 2):
                if index + 1 not in outcomes:
                    group.create_task(attempt(index))
        for index in range(start, start + 2):
            result = outcomes[index + 1]
            if result["successes"] == 1:
                verified = await verify_recovery(
                    evaluation,
                    str(result["episode"]),
                    seed,
                    replay,
                    events,
                    mode="twin",
                )
                if verified is not None:
                    return verified
    return None


async def verify_recovery(
    evaluation: Evaluation,
    episode: str,
    seed: int,
    replay: tuple[int, ...],
    events: Path,
    *,
    mode: Literal["direct", "twin"],
) -> str | None:
    previous = [row for row in read_events(events) if row.get("episode") == episode]
    if any(row.get("event") == "recovery_rejected" for row in previous):
        return None
    draft = next(
        (str(row["draft"]) for row in previous if row.get("event") == "recovery_draft"),
        None,
    )
    if draft is None:
        try:
            draft = await evaluation.worker.run(episode)
        except DistillationRejected as error:
            report_event(
                events,
                {
                    "event": "recovery_rejected",
                    "episode": episode,
                    "reason": str(error),
                },
            )
            return None
        if draft is None:
            return None
        report_event(
            events, {"event": "recovery_draft", "episode": episode, "draft": draft}
        )
    try:
        await evaluation.verify(draft, replay)
    except ReplayRejected as error:
        report_event(
            events,
            {"event": "recovery_rejected", "episode": episode, "reason": str(error)},
        )
        return None
    report_event(
        events,
        {
            "event": "twin_verified",
            "seed": seed,
            "episode": episode,
            "skill": draft,
            "mode": mode,
        },
    )
    return draft


@command_line.default
async def main(
    *,
    station_binary: Path,
    train: tuple[int, ...],
    replay: tuple[int, ...],
    held_out: tuple[int, ...],
    workspace_dir: Path,
    baseline_skill: Path,
    max_turns: Annotated[
        int, cyclopts.Parameter(validator=cyclopts.validators.Number(gt=0))
    ] = 18,
    oracle_results: Path | None = None,
) -> int:
    splits = train, replay, held_out
    seeds = train + replay + held_out
    if not all(splits) or len(set(seeds)) != len(seeds):
        raise ValueError(
            "Training, replay and held-out seeds must be nonempty and disjoint"
        )
    if len(held_out) != 10:
        raise ValueError("Use exactly ten matched held-out layouts")
    if not station_binary.is_file() or not baseline_skill.is_dir():
        raise ValueError(
            "Supply the station binary and the pilot's verified skill directory"
        )
    load_environment()
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY before running the benchmark")

    workspace_dir.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(workspace_dir / "benchmark-lock.sqlite3", timeout=0)
    ) as lock:
        # INVARIANT: Only one evaluator can bill against the workspace spend ledger.
        lock.execute("BEGIN EXCLUSIVE")
        return await run_benchmark(
            station_binary,
            train,
            replay,
            held_out,
            workspace_dir,
            baseline_skill,
            max_turns,
            oracle_results,
        )


async def run_benchmark(
    station_binary: Path,
    train: tuple[int, ...],
    replay: tuple[int, ...],
    held_out: tuple[int, ...],
    workspace: Path,
    baseline_skill: Path,
    max_turns: int,
    oracle_results: Path | None,
) -> int:
    events = workspace / "results.jsonl"
    previous = read_events(events)
    seeds = train + replay + held_out
    settings = {
        "train": list(train),
        "replay": list(replay),
        "held_out": list(held_out),
        "max_turns": max_turns,
        "baseline": baseline_skill.name,
    }
    if previous and previous[0].get("settings") != settings:
        raise ValueError("The benchmark settings differ from the saved run")
    verified = next(
        (str(row["verified_skill"]) for row in previous if "verified_skill" in row),
        None,
    )
    if not previous:
        if oracle_results is None:
            from benchmark import oracle

            if await oracle(station_binary=station_binary, seeds=seeds):
                return 1
        else:
            proven = {
                row["seed"]
                for row in read_events(oracle_results)
                if row.get("success") is True
                and row.get("obstacle_contacts") == 0
                and row.get("api_cost_usd") == 0
            }
            if not set(seeds) <= proven:
                raise ValueError("The oracle report must verify every selected layout")
        report_event(events, {"settings": settings})
    async with AsyncOpenAI(base_url="https://api.openai.com/v1") as client:
        budget = BudgetedResponses(client, ledger=workspace / "spend.jsonl")
        evaluation = Evaluation(station_binary, workspace, budget, max_turns)
        try:
            evaluation.skill_id = verified or await qualify(
                evaluation, baseline_skill, train, replay, events
            )
            await compare(evaluation, held_out, events)
        finally:
            report_event(events, {"total_committed_usd": str(budget.committed_usd)})
    return 0


if __name__ == "__main__":
    command_line()
