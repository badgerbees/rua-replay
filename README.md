<p align="center">
  <img src="docs/Impulse1_Logo.jpeg" width="144" alt="Caduceus RUA logo">
</p>

<h1 align="center">Caduceus RUA ☤</h1>

<p align="center">Learn a skill on one robot arm. Run it on another.</p>

Caduceus brings the **Hermes Agent loop** to robotics. When a robot gets stuck, Caduceus records the failure, tries a fix in simulation, and saves it as a skill once it passes replay. An SO-101 and a UR5e can use that same skill to move a block into a tray, adjusting the moves to where the objects are and how each arm grips the block.

[Demos](#watch-the-skill-transfer) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart)

## Watch the skill transfer

https://github.com/user-attachments/assets/fa313518-7f69-4ecb-85bd-1a02fd09b736

[Download the comparison (MP4)](docs/demos/side-by-side.mp4)

Both arms run the same [pick-and-place skill](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/) in MuJoCo. The UR5e benchmark’s model calls the same local transfer tool used by the UR5e in the video. To see the runner resolve waypoints for different starting positions, add `--so101-seed 16 --ur5e-seed 23` to the offline quickstart. [Demo runner](examples/mujoco_sim/verify_skill_transfer.py)

In the UR5e clip, the block falls into the tray before the arm finishes descending. The scorer counts a placement when the block is released and settles in the tray with zero obstacle contacts.

## How it works

1. **Bind the skill to the scene.** The procedure describes the task. The runner reads the current block, tray, and obstacle poses and uses the [SO-101](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/so101.yaml) or [UR5e](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml) binding to resolve the arm’s waypoints.
2. **Execute and check feedback.** The Rust station admits each move against its limits. The runner checks the grasp before transfer and verifies placement after release. [Safety invariants](docs/control-invariants.md)
3. **Learn from a bailout.** SQLite records the failed episode. A simulator twin restores the scene so the system can try recoveries and draft an override from a successful trace. Promotion requires a collision-free replay, task postconditions, and a regression check on the original arm.

## Benchmarks

We evaluated GPT-6.2 Sol in MuJoCo on 10 matched SO-101 layouts and five held-out UR5e layouts. A placement succeeds when the block settles in the tray after release with zero obstacle contacts.

| Arm | Setup | Placed | Obstacle contacts | Turns/run | Cost/success |
| --- | --- | ---: | ---: | ---: | ---: |
| SO-101 | Raw Sol | 8/10 | 1 | 14.3 | $0.0881 |
| SO-101 | Verified SO-101 skill | **10/10** | 0 | 7.9 | $0.0397 |
| UR5e | Raw Sol | 3/5 | 1 | 16.2 | $0.1507 |
| UR5e | Same SO-101 skill | 0/5 | 18 | 16.8 | — |
| UR5e | Adapted skill + local grasp check | **5/5** | 0 | 2.0 | $0.0122 |

**What changed between arms.** Both arms use the same task procedure. In the benchmark report, **v2** is the skill verified on SO-101. **v3** adapts it to UR5e with a higher carry route and a local tool that checks the grasp and starts the transfer in one call. The benchmark measures those two changes together. At the observed completion rates and API costs, the estimated break-even against raw Sol on UR5e was **7 runs**, including the cost of building and verifying the adapted skill. [Per-layout results, methodology, and cost calculation](docs/benchmarks/README.md)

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
