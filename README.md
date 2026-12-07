# Caduceus RUA ☤

**Learn a skill on one robot arm. Run it on another.**

Caduceus uses a shared procedure and arm-specific bindings to turn live scene observations into station commands.

[Demos](#watch-the-skill-transfer) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart) · [CI](https://github.com/badgerbees/caduceus-rua/actions/workflows/check.yml)

## Watch the skill transfer

| SO-101 · shared procedure | UR5e · same skill with an embodiment override |
| --- | --- |
| [![SO-101 picks and places a block in MuJoCo](docs/demos/so101.jpg)](docs/demos/so101.mp4) | [![UR5e picks and places a block in MuJoCo](docs/demos/ur5e.jpg)](docs/demos/ur5e.mp4) |
| [SO-101 demo (MP4)](docs/demos/so101.mp4) | [UR5e demo (MP4)](docs/demos/ur5e.mp4) |

Both clips execute the same verified [pick-and-place skill](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/) in MuJoCo. The local runner reads the live block, tray, and obstacle poses, then resolves the skill’s waypoints using [`so101.yaml`](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/so101.yaml) or [`ur5e.yaml`](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml). It sends those moves through the station and checks grasp and placement from simulator feedback. Both arms placed the block with zero obstacle contacts.

The UR5e benchmark’s model calls the same local transfer tool that the demo invokes directly. To see the runner recompute waypoints for new starting positions, add `--so101-seed 16 --ur5e-seed 23` to the offline quickstart. [Demo runner source](examples/mujoco_sim/verify_skill_transfer.py)

## The learning loop

![Live scene observations and the arm profile resolve a verified skill. A bailout records the scene for twin recovery, replay, and promotion into the verified catalog.](docs/demos/skill-loop.svg)

Recovery starts after a bailout. Passing drafts return to the verified catalog for future episodes. The Rust station owns motion admission and joint limits throughout. [Safety invariants](docs/control-invariants.md)

## Benchmarks

[![Completion on matched MuJoCo layouts. SO-101 raw 8/10, verified v2 10/10. UR5e raw 3/5, unadapted v2 0/5, adapted v3 with local feedback 5/5. UR5e v3 averaged 2.0 model turns and $0.0122 API cost per success with a seven-run break-even.](docs/benchmarks/completion.svg)](docs/benchmarks/README.md)

UR5e v3 combines the embodiment override with local grasp verification. All five held-out runs completed with zero obstacle contacts. [Full results, methodology, and per-layout data](docs/benchmarks/README.md)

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
