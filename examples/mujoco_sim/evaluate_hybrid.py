import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
from shutil import copytree

import cyclopts
from benchmark_budget import BudgetedResponses
from evaluate_procedural import (
    CONDITIONS,
    Evaluation,
    metrics,
    read_events,
    report_event,
    summarize,
)
from openai import AsyncOpenAI

from hebbian_rua.client.environment import load_environment

command_line = cyclopts.App(
    help="Compare hybrid recovery against the saved four-condition evaluation."
)


@command_line.default
async def main(*, station_binary: Path, previous: Path, workspace: Path) -> None:
    old = read_events(previous / "results.jsonl")
    seeds = tuple(range(10, 20))
    settings = old[0].get("settings") if old else None
    if not isinstance(settings, dict) or settings.get("held_out") != list(seeds):
        raise ValueError("Supply the completed comparison for seeds 10 through 19")
    previous_rows = {
        name: [row for row in old if row.get("variant") == name]
        for name, _, _ in CONDITIONS
    }
    if any(
        sorted(int(str(row["seed"])) for row in rows) != list(seeds)
        for rows in previous_rows.values()
    ):
        raise ValueError("The original comparison is missing matched results")
    skill = next(str(row["verified_skill"]) for row in old if "verified_skill" in row)
    source = previous / "skills" / "verified" / skill
    destination = workspace / "skills" / "verified" / skill
    results = workspace / "hybrid.jsonl"
    workspace.mkdir(parents=True, exist_ok=True)
    load_environment()
    with closing(
        sqlite3.connect(workspace / "benchmark-lock.sqlite3", timeout=0)
    ) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        if not destination.exists():
            copytree(source, destination)
        async with AsyncOpenAI(base_url="https://api.openai.com/v1") as client:
            budget = BudgetedResponses(client, ledger=workspace / "spend.jsonl")
            evaluation = Evaluation(
                station_binary, workspace, budget, 18, skill_id=skill
            )
            await run_hybrid(evaluation, seeds, results)
    hybrid = [row for row in read_events(results) if row.get("variant") == "hybrid"]
    report_event(
        results,
        {
            name: summarize(rows)
            for name, rows in (previous_rows | {"hybrid": hybrid}).items()
        },
    )


async def run_hybrid(
    evaluation: Evaluation, seeds: tuple[int, ...], results: Path
) -> None:
    completed = {
        row["seed"] for row in read_events(results) if row.get("variant") == "hybrid"
    }

    async def trial(seed: int) -> None:
        result = await evaluation.trial(seed, model="hybrid", use_skill=True)
        report_event(results, {"variant": "hybrid", "seed": seed, **metrics([result])})

    for index in range(0, len(seeds), 2):
        async with asyncio.TaskGroup() as group:
            for seed in seeds[index : index + 2]:
                if seed not in completed:
                    group.create_task(trial(seed))


if __name__ == "__main__":
    command_line()
