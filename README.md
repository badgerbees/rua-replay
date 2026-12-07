# Caduceus RUA ☤

**Learn a skill on one robot arm. Run it on another.**

An SO-101 and a UR5e can use the same pick-and-place skill. Caduceus checks where the block and tray are, then adjusts the moves for each arm’s gripper.

**The Hermes Agent loop for robotics.** After a failed attempt, the system saves what happened, tries a recovery in simulation, and turns a successful recovery into a skill it can use next time. Caduceus replays the draft before approving it. The approved skill then gives the next run a procedure to follow on either arm.

[Demos](#watch-the-skill-transfer) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart)

## Watch the skill transfer

| SO-101 · shared procedure | UR5e · same skill with an embodiment override |
| --- | --- |
| [![SO-101 picks and places a block in MuJoCo](docs/demos/so101.jpg)](docs/demos/so101.mp4) | [![UR5e picks and places a block in MuJoCo](docs/demos/ur5e.jpg)](docs/demos/ur5e.mp4) |
| [SO-101 demo (MP4)](docs/demos/so101.mp4) | [UR5e demo (MP4)](docs/demos/ur5e.mp4) |

Both clips run the same [pick-and-place skill](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/) in MuJoCo. The UR5e benchmark’s model calls the same local transfer tool used in the UR5e clip. To see the runner resolve waypoints for different starting positions, add `--so101-seed 16 --ur5e-seed 23` to the offline quickstart. [Demo runner](examples/mujoco_sim/verify_skill_transfer.py)

## How it works

1. **Bind the skill to the scene.** The procedure describes the task. The runner reads the current block, tray, and obstacle poses and uses the [SO-101](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/so101.yaml) or [UR5e](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml) binding to resolve the arm’s waypoints.
2. **Execute and check feedback.** The Rust station admits each move against its limits. The runner checks the grasp before transfer and verifies placement after release. [Safety invariants](docs/control-invariants.md)
3. **Learn from a bailout.** SQLite records the failed episode. A simulator twin restores the scene so the system can try recoveries and draft an override from a successful trace. Promotion requires a collision-free replay, task postconditions, and a regression check on the original arm.

## Benchmarks

**Successful placements in MuJoCo.** The block must settle in the tray after release with zero obstacle contacts.

| Sol setup | SO-101 | UR5e |
| --- | ---: | ---: |
| Raw model | 8/10 | 3/5 |
| SO-101 skill v2 | **10/10** | 0/5 |
| UR5e skill v3 + local feedback | — | **5/5** |

The UR5e result measures the embodiment override and local grasp verification together. On the five held-out layouts, that setup averaged **2.0 model turns** and **$0.0122 in API cost per success**. [Full metrics, trial data, and methodology](docs/benchmarks/README.md)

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
