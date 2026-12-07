# Caduceus RUA

**The Hermes Agent loop for physical agents.** Caduceus remembers what worked on a robot, uses simulator twins to learn from failures, and carries replay-verified skills across robot arms through embodiment overrides.

## Watch the skill transfer

| SO-101 · shared procedure | UR5e · same skill with an embodiment override |
| --- | --- |
| [![SO-101 picks and places a block in MuJoCo](docs/demos/so101.jpg)](docs/demos/so101.mp4) | [![UR5e picks and places a block in MuJoCo](docs/demos/ur5e.jpg)](docs/demos/ur5e.mp4) |
| [SO-101 demo (MP4)](docs/demos/so101.mp4) | [UR5e demo (MP4)](docs/demos/ur5e.mp4) |

Both clips show new scripted runs through the station in MuJoCo. Each arm placed the block with zero obstacle contacts and zero model calls.

## How it works

- **Remember episodes.** SQLite records requested actions, station outcomes, revisions, and bailout evidence. The model can consult earlier episodes while using live observations to plan.
- **Load a shared skill.** The model first sees a catalog, then requests the selected procedure and bindings. One [pick-and-place package](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/) holds the shared procedure. [SO-101](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/so101.yaml) inherits it, and [UR5e](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml) supplies its own jaw orientation and waypoints.
- **Recover in a twin, then verify.** Restore a failed simulator scene, try a recovery, and distill a draft from a successful trace. Promotion requires closed-loop replay, task postconditions, and zero obstacle contacts. The deterministic Rust station owns motion admission, limits, and safety throughout.

## Benchmarks

**SO-101 · 10 matched layouts, seeds 10–19**

| Condition | Successful layouts | Obstacle contacts | Avg. model turns | API cost per success |
| --- | ---: | ---: | ---: | ---: |
| Raw Sol | 8/10 | 1 | 14.3 | $0.0881 |
| Sol + verified v2 | **10/10** | **0** | 7.9 | **$0.0397** |

**UR5e · 5 matched held-out layouts, seeds 20–24**

| Condition | Successful layouts | Obstacle contacts | Skill bailouts | Avg. model turns | API cost per success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Sol | 3/5 (60%) | 1 | 0 | 16.2 | $0.1507 |
| Sol + unadapted SO-101 v2 | 0/5 (0%) | 18 | 0 | 16.8 | — |
| Sol + verified UR5e v3 and local feedback | **5/5 (100%)** | **0** | 0 | **2.0** | **$0.0122** |

V3 verifies the lift and starts transfer in the same station-tool call. The result measures the embodiment override together with that local feedback step. The archived API receipts give a **7-run amortized break-even** against raw UR5e at the observed completion rates. [Method, per-layout results, and calculation](docs/benchmarks/README.md)

## Quickstart

Use Linux or WSL2 with [uv, Rust, and the source prerequisites](docs/install-from-source.md#prepare-the-checkout). The one-time setup downloads dependencies and pinned robot assets. On a prepared checkout, the scripted verification and focused tests take under two minutes at **$0 API spend**.

1. **Prepare the station and robot assets.**

   ```sh
   uv run --frozen rua-dev setup
   uv run --frozen cargo build --locked -p hebbian-rua-server
   uv run --frozen python examples/mujoco_sim/prepare_ur5e.py .cache/ur5e
   ```

2. **Verify the bundled skill on both arms.**

   ```sh
   uv run --frozen python examples/mujoco_sim/verify_skill_transfer.py \
     --station-binary target/debug/hebbian-rua-server \
     --ur5e-profile .cache/ur5e/ur5e.toml
   ```

3. **Check the Python boundaries and run the focused tests.**

   ```sh
   uv run --frozen lint-imports
   uv run --frozen pytest tests/test_procedural_memory.py tests/test_pick_place_scorer.py tests/test_procedural_benchmark_budget.py
   ```

For the full suite, run `uv run pytest`. For camera capture, video export, fixtures, and evaluation, see the [MuJoCo guide](examples/mujoco_sim/README.md).

## Architecture and acknowledgments

The provider-neutral Python client wraps station tools with memory and skill loading. MuJoCo supplies the simulator plant and independent task scorer. Start with the [Python client guide](hebbian_rua/client/README.md) and [station control invariants](docs/control-invariants.md).

Built on [Hebbian RUA](https://github.com/Hebbian-Robotics/rua), which provides the Rust station runtime and SDKs. [MIT license](LICENSE)
