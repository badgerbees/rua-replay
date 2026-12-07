# Caduceus RUA ☤

<p align="center">
  <a href="#watch-the-skill-transfer">Demos</a> ·
  <a href="#the-learning-loop">How it works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/control-invariants.md">Safety</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Runtime-Rust%20%2B%20Python-orange?style=for-the-badge" alt="Runtime: Rust and Python">
  <img src="https://img.shields.io/badge/Simulator-MuJoCo-blue?style=for-the-badge" alt="Simulator: MuJoCo">
  <img src="https://img.shields.io/badge/Arms-SO--101%20%7C%20UR5e-blueviolet?style=for-the-badge" alt="Arms: SO-101 and UR5e">
</p>

**Robots should carry experience from one episode to the next.** Caduceus brings the Hermes Agent learning loop to robotics. It records execution failures, explores recoveries in MuJoCo twins, and turns successful recoveries into replay-verified skills that can transfer across robot arms.

On five held-out UR5e layouts, **Sol with v3 and local feedback passed 5/5 in 2.0 model turns on average**, with **91.9% lower API cost per success** than raw Sol. [See the benchmark](#benchmarks)

## Watch the skill transfer

| SO-101 · shared procedure | UR5e · same skill with an embodiment override |
| --- | --- |
| [![SO-101 picks and places a block in MuJoCo](docs/demos/so101.jpg)](docs/demos/so101.mp4) | [![UR5e picks and places a block in MuJoCo](docs/demos/ur5e.jpg)](docs/demos/ur5e.mp4) |
| [SO-101 demo (MP4)](docs/demos/so101.mp4) | [UR5e demo (MP4)](docs/demos/ur5e.mp4) |

Both clips run the same canonical [pick-and-place skill](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/) through the station in MuJoCo. [SO-101](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/so101.yaml) inherits the shared procedure. [UR5e](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml) applies its own jaw orientation and waypoints. Both runs finished with **zero obstacle contacts and zero model calls**.

## The learning loop

| Capability | What happens in an episode |
| --- | --- |
| **Procedural memory** | SQLite stores requested actions, station outcomes, state revisions, and bailout evidence. Later episodes can retrieve that evidence alongside live observations. |
| **One skill, multiple arms** | The model sees a skill catalog first. Loading a skill reveals its `procedure.md`, structured bindings from `skill.yaml`, and the selected embodiment reference. |
| **Failed-scene twin recovery** | Restore the recorded failure state, try recoveries in parallel MuJoCo twins, and distill a successful trace into a candidate skill or override. |
| **Replay-gated promotion** | A draft must pass closed-loop replay, satisfy task postconditions, and finish with zero obstacle contacts. The embodiment benchmark also checks for regression on the source arm. |
| **Station-owned safety** | The deterministic Rust station checks state revisions and owns motion admission, joint limits, and safety enforcement. |
| **Local feedback execution** | The UR5e v3 tool verifies the lift and starts the carry within one call, using live feedback while the grasp holds. |

## Benchmarks

### SO-101 · 10 matched layouts, seeds 10–19

| Condition | Successful layouts | Obstacle contacts | Avg. model turns | API cost per success |
| --- | ---: | ---: | ---: | ---: |
| Raw Sol | 8/10 | 1 | 14.3 | $0.0881 |
| **Sol + verified v2** | **10/10** | **0** | **7.9** | **$0.0397** |

### UR5e · 5 matched held-out layouts, seeds 20–24

| Condition | Successful layouts | Obstacle contacts | Skill bailouts | Avg. model turns | API cost per success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Sol | 3/5 (60%) | 1 | 0 | 16.2 | $0.1507 |
| Sol + unadapted SO-101 v2 | 0/5 (0%) | 18 | 0 | 16.8 | — |
| **Sol + verified UR5e v3 and local feedback** | **5/5 (100%)** | **0** | 0 | **2.0** | **$0.0122** |

The unadapted SO-101 skill recorded 18 obstacle contacts on UR5e. V3 pairs a higher carry route with local lift verification. The table measures that combined configuration. At the observed completion rates, the build cost breaks even after **7 runs** against raw Sol on UR5e. [Method, per-layout results, and calculation](docs/benchmarks/README.md)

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

- The **provider-neutral Python client** wraps station tools with memory and skill loading. Model adapters support OpenAI, Anthropic, and Gemini. [Python client guide](hebbian_rua/client/README.md)
- **MuJoCo** supplies the simulator plant and independent task scorer. The **Rust station** admits and executes motions through the same station interface used by the rest of the project. [Station control invariants](docs/control-invariants.md)

Built on [Hebbian RUA](https://github.com/Hebbian-Robotics/rua), which provides the Rust station runtime and SDKs. [MIT license](LICENSE)
