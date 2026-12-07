# Benchmark results

[Per-layout CSV](trials.csv) · [UR5e build-cost totals](ur5e-build-costs.json)

`trials.csv` contains scored seed, success, obstacle contacts, skill bailouts, actor turns, and settled runtime API cost. Rows contain only the measurements needed to recompute the published tables. A successful trial leaves the block settled and released in the tray with zero obstacle contacts.

- **SO-101**, seeds 10–19, compares raw GPT-6.2 Sol with Sol using the replay-verified SO-101 v2 procedure.
- **UR5e**, seeds 20–24, compares raw Sol, Sol with the unmodified SO-101 v2 procedure, and Sol with the verified UR5e v3 embodiment reference and local feedback execution. The raw and v2 arms used the earlier bailout policy. The transfer tool in v3 verifies the lifted block and starts the carry within a single tool call. The measured effect is the combined v3 configuration.
- **Qualification** used separate UR5e layouts, with seed 25 supplying the promoted recovery. The promotion gate scored 10/10 collision-free on SO-101 and passed the restored UR5e failure. The SO-101 gate used a scripted closed-loop runner at zero API cost. The paid SO-101 benchmark is a separate measurement.

Recompute the published tables and amortization with no simulator, API key, or network access.

```sh
uv run --no-project python docs/benchmarks/summarize.py
```

Break-even uses the same expected number of successful placements. Compute the raw policy's API cost per success, multiply by v3's observed success rate, then subtract v3 API cost per run. Divide the total UR5e build cost by that saving and round up. The build total includes qualification, twin exploration, distillation, and replay, including failed attempts. With the observed results, it takes seven v3 runs to amortize build spend against raw Sol. The unadapted policy produced zero successes, so its cost per success is undefined.

The [offline verification command](../../README.md#quickstart) tests the released skill on both simulators using live station feedback. It can reproduce the demonstration without re-running the provider-backed benchmark.
