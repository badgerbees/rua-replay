# Benchmark results

[Per-layout CSV](trials.csv) · [UR5e build-cost totals](ur5e-build-costs.json)

`trials.csv` contains scored seed, success, obstacle contacts, skill bailouts, actor turns, and settled runtime API cost. Rows contain only the measurements needed to recompute the published tables. A successful trial leaves the block settled and released in the tray with zero obstacle contacts.

- **SO-101**, seeds 10–19, compares raw GPT-6.2 Sol with Sol using the replay-verified SO-101 v2 procedure.
- **UR5e**, seeds 20–24, compares raw Sol, Sol with the unmodified SO-101 v2 procedure, and Sol with the verified UR5e v3 embodiment reference and local feedback execution. The raw and v2 arms used the earlier bailout policy. The transfer tool in v3 verifies the lifted block and starts the carry within a single tool call. The measured effect is the combined v3 configuration.
- **Qualification** used separate UR5e layouts, with seed 25 supplying the promoted recovery. The promotion gate scored 10/10 collision-free on SO-101 and passed the restored UR5e failure. The SO-101 gate used a scripted closed-loop runner at zero API cost. The paid SO-101 benchmark is a separate measurement.

## Results by condition

| Arm | Condition | Completed | Contacts | Bailouts | Avg. model turns | API cost per success |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SO-101 | Raw Sol | 8/10 | 1 | 0 | 14.3 | $0.0881 |
| SO-101 | Sol + verified v2 | 10/10 | 0 | 0 | 7.9 | $0.0397 |
| UR5e | Raw Sol | 3/5 | 1 | 0 | 16.2 | $0.1507 |
| UR5e | Sol + unadapted SO-101 v2 | 0/5 | 18 | 0 | 16.8 | — |
| UR5e | Sol + verified v3 and local feedback | 5/5 | 0 | 0 | 2.0 | $0.0122 |

Recompute the cross-arm table and amortization locally.

```sh
uv run --no-project python docs/benchmarks/summarize.py
```

Break-even uses the same expected number of successful placements. Compute the raw policy's API cost per success, multiply by v3's observed success rate, then subtract v3 API cost per run. Divide the total UR5e build cost by that saving and round up. The build total includes qualification, twin exploration, distillation, and replay, including failed attempts. With the observed results, it takes seven v3 runs to amortize build spend against raw Sol. The unadapted policy produced zero successes, so its cost per success is undefined.

The [offline verification command](../../README.md#quickstart) tests the released skill on both simulators using live station feedback. It can reproduce the demonstration without re-running the provider-backed benchmark.

## UR5e camera benchmark

GPT-6.2 Sol used live MuJoCo camera frames and camera-derived scene estimates on five matched layouts, seeds 50–54. The simulator independently scored placement and obstacle contacts. On seeds 51 and 53, the first gripper close was replaced with an open-jaw command in every condition. [Per-layout camera results](camera-trials.csv) · [Reproduction commands](../../examples/mujoco_sim/README.md#camera-driven-model-comparison)

| Sol setup | Placed | Contacts | Grasp retries | Avg. turns | Median time to placement | API cost/success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw station tools | 2/5 | 22 | 13 | 11.6 | 70.6 s | $0.2374 |
| SO-101 skill as text | 0/5 | 0 | 13 | 11.0 | — | — |
| UR5e skill as text | 0/5 | 0 | 6 | 7.0 | — | — |
| Verified UR5e skill with local execution | **5/5** | **0** | 2 | **1.0** | **15.6 s** | **$0.0091** |

The local executor resolved waypoints from the camera, recovered both injected misses, and completed the carry and release within one tool call. Its five trials cost $0.0452675 in total. The median includes successful trials only. The first three conditions ran concurrently and the executor ran separately, so the wall-clock comparison is approximate.

### Replay of a distilled camera skill

Luna turned the successful recovery on seed 51 into a structured placement program for $0.0035428. The draft passed camera replay on all five separate layouts, seeds 55–59, with zero obstacle contacts. It recovered both injected misses, on seeds 56 and 58, and was promoted to the verified catalog. This replay used the local executor with the generated program. [Distillation and replay walkthrough](../../examples/mujoco_sim/README.md#learn-an-executable-camera-skill)
