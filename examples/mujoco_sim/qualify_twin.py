import sqlite3
from contextlib import closing
from pathlib import Path

import cyclopts
from benchmark_budget import BudgetedResponses
from evaluate_procedural import Evaluation, qualify, report_event
from openai import AsyncOpenAI

from hebbian_rua.client.environment import load_environment

command_line = cyclopts.App(
    help="Qualify new v2 skills from simulator failure snapshots."
)


@command_line.default
async def main(*, station_binary: Path, baseline_skill: Path, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    qualification = workspace / "twin-qualification"
    qualification.mkdir(exist_ok=True)
    events = qualification / "qualification.jsonl"
    load_environment()
    with closing(
        sqlite3.connect(workspace / "benchmark-lock.sqlite3", timeout=0)
    ) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        async with AsyncOpenAI(base_url="https://api.openai.com/v1") as client:
            budget = BudgetedResponses(client, ledger=workspace / "spend.jsonl")
            evaluation = Evaluation(station_binary, qualification, budget, 18)
            initial = budget.committed_usd
            try:
                await qualify(
                    evaluation, baseline_skill, (0, 2), (3,), events, all_seeds=True
                )
            finally:
                report_event(
                    events,
                    {
                        "qualification_cost_usd": str(budget.committed_usd - initial),
                        "total_committed_usd": str(budget.committed_usd),
                    },
                )


if __name__ == "__main__":
    command_line()
