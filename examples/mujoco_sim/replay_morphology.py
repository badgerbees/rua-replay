import asyncio
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import cyclopts
from benchmark import Score
from benchmark_budget import BudgetedResponses
from evaluate_morphology import REGRESSION_SEEDS, SKILL_ID, install_base
from evaluate_procedural import Evaluation, metrics, read_events, report_event
from openai import AsyncOpenAI
from pick_place import PickPlaceLayout

from hebbian_rua.client.llm.types import RobotToolCall
from hebbian_rua.memory.models import TraceStep
from hebbian_rua.memory.runtime import EpisodeRobotTools

command_line = cyclopts.App(
    help="Replay archived SO-101 station requests without calling a model."
)


def recorded_tapes(source: Path, seeds: tuple[int, ...]) -> dict[int, list[TraceStep]]:
    reported_turns = {
        int(str(row["seed"])): int(str(row["turns"]))
        for row in read_events(source / "results.jsonl")
        if row.get("variant") == "sol_skill" and row.get("successes") == 1
    }
    expected = {(*PickPlaceLayout.seeded(seed).tray, 0.006): seed for seed in seeds}
    tapes: dict[int, list[TraceStep]] = {}
    uri = (source / "memory.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as database:
        for (episode,) in database.execute("SELECT id FROM episodes WHERE success = 1"):
            steps = [
                TraceStep.model_validate_json(payload)
                for (payload,) in database.execute(
                    "SELECT payload FROM steps WHERE episode = ? ORDER BY id",
                    (episode,),
                )
            ]
            if not any(
                step.tool == "load_skill" and not step.is_error for step in steps
            ):
                continue
            scene = next(
                (step.scene_observation for step in steps if step.scene_observation),
                None,
            )
            if scene is None:
                continue
            tray = scene.get("tray_position_metres")
            if not isinstance(tray, list):
                continue
            seed = expected.get(tuple(tray))
            if seed is not None and max(
                step.turn or 0 for step in steps
            ) == reported_turns.get(seed):
                if seed in tapes:
                    raise ValueError(
                        f"Multiple recorded episodes match SO-101 seed {seed}"
                    )
                tapes[seed] = steps
    if set(tapes) != set(seeds):
        raise ValueError(
            "The archived run does not provide all verified SO-101 command traces"
        )
    return tapes


async def replay_recorded(
    evaluation: Evaluation,
    source: Path,
    seeds: tuple[int, ...],
    results: Path,
) -> bool:
    tapes = recorded_tapes(source, seeds)
    outcomes = {
        int(str(row["seed"])): row.get("successes") == 1
        and row.get("obstacle_contacts") == 0
        for row in read_events(results)
        if row.get("event") == "recorded_so101_regression"
    }

    async def run(seed: int) -> None:
        async def drive(session: EpisodeRobotTools, _read: Callable[[], Score]) -> None:
            turns: dict[int, list[RobotToolCall]] = defaultdict(list)
            for index, step in enumerate(tapes[seed], start=1):
                payload = (
                    {"id": evaluation.skill_id}
                    if step.tool == "load_skill"
                    else step.requested
                )
                turns[step.turn or index].append(
                    RobotToolCall(step.call_id, step.tool, payload)
                )
            for calls in turns.values():
                observed = await session.observe()
                answers = await session.execute(
                    calls, expected_revisions=observed.revisions
                )
                if any(answer.halt or answer.interrupted for answer in answers):
                    return

        trial = await evaluation.trial(
            seed,
            use_skill=True,
            embodiment="so101",
            recovery_driver=drive,
            trace=True,
        )
        outcomes[seed] = trial.score.success
        report_event(
            results,
            {
                "event": "recorded_so101_regression",
                "seed": seed,
                **metrics([trial]),
            },
        )

    for index in range(0, len(seeds), 2):
        async with asyncio.TaskGroup() as tasks:
            for seed in seeds[index : index + 2]:
                if seed not in outcomes:
                    tasks.create_task(run(seed))
    return set(outcomes) == set(seeds) and all(outcomes.values())


@command_line.default
async def main(*, station_binary: Path, source_run: Path, workspace: Path) -> int:
    workspace.mkdir(parents=True, exist_ok=True)
    async with AsyncOpenAI(
        api_key="unused-local-regression", base_url="http://127.0.0.1:1"
    ) as client:
        budget = BudgetedResponses(client)
        evaluation = Evaluation(
            station_binary, workspace / "tape-station", budget, 18, skill_id=SKILL_ID
        )
        install_base(evaluation, source_run)
        passed = await replay_recorded(
            evaluation,
            source_run,
            REGRESSION_SEEDS,
            workspace / "recorded-regression.jsonl",
        )
        return 0 if passed else 1


if __name__ == "__main__":
    command_line()
