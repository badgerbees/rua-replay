import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path


def main() -> None:
    directory = Path(__file__).resolve().parent
    trials: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with (directory / "trials.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            trials[row["arm"], row["condition"]].append(row)

    print(
        "| Arm | Condition | Successes | Contacts | Bailouts | Avg. turns | Cost/success |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    totals: dict[tuple[str, str], tuple[int, int, Decimal]] = {}
    for key, rows in trials.items():
        arm, condition = key
        successes = sum(int(row["success"]) for row in rows)
        contacts = sum(int(row["obstacle_contacts"]) for row in rows)
        bailouts = sum(int(row["skill_bailouts"]) for row in rows)
        turns = sum(int(row["model_turns"]) for row in rows)
        cost = sum((Decimal(row["runtime_cost_usd"]) for row in rows), Decimal(0))
        totals[key] = (successes, len(rows), cost)
        cost_per_success = f"${cost / successes:.4f}" if successes else "N/A"
        print(
            f"| {arm} | {condition} | {successes}/{len(rows)} | {contacts} | "
            f"{bailouts} | {turns / len(rows):.1f} | {cost_per_success} |"
        )

    costs = json.loads(
        (directory / "ur5e-build-costs.json").read_text(encoding="utf-8")
    )
    build = sum((Decimal(value) for value in costs.values()), Decimal(0))
    raw_successes, _, raw_cost = totals["ur5e", "raw_sol"]
    v3_successes, v3_runs, v3_cost = totals["ur5e", "verified_v3_local_feedback"]
    saved = (
        Fraction(v3_successes, v3_runs) * Fraction(raw_cost) / raw_successes
        - Fraction(v3_cost) / v3_runs
    )
    if saved > 0:
        print(
            f"\nUR5e build cost ${build}. Break-even after {math.ceil(Fraction(build) / saved)} v3 runs."
        )
    else:
        print(f"\nUR5e build cost ${build}. No break-even at the observed rates.")


if __name__ == "__main__":
    main()
