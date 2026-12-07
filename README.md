<p align="center">
  <img src="docs/Impulse1_Logo.jpeg" width="144" alt="rua-replay logo">
</p>

<h1 align="center">rua-replay</h1>

<p align="center">Learn a skill on one robot arm. Run it on another.</p>

rua-replay brings the **Hermes Agent loop** to **Robot-Use Agents (RUA)**, a toolkit that lets AI agents observe and control robot arms. When an arm gets stuck, rua-replay records the failure, tries recoveries in simulation, and uses replay to verify what it learned before saving it. A skill starts on one arm. Another supported arm can reuse the same procedure and learn an adaptation for its own gripper and range of motion. Each run computes its targets from the current scene. The demo below shows this workflow from SO-101 to UR5e.

<p align="center">
  <a href="#watch-the-skill-transfer">Demos</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/write-a-skill.md">Write a skill</a>
</p>

## Watch the skill transfer

On the left, **SO-101 runs the original pick-and-place skill**, first learned and verified on that arm. On the right, **UR5e runs the same procedure with an adaptation rua-replay learned automatically in simulation**. The runner computes the moves for the block and tray it sees in that run.

https://github.com/user-attachments/assets/859092d8-41cc-4244-8761-71295a47dae0

[Download the comparison (MP4)](docs/demos/side-by-side.mp4)

When the original skill failed on UR5e, rua-replay restored the failed scene in a MuJoCo twin and tried recoveries. A successful run supplied a new jaw angle and a higher carry path. rua-replay drafted those settings as an arm-specific override and approved them after replay checks on both arms. [Shared skill](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/) · [UR5e override](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml)

To try different starting positions, add `--so101-seed 16 --ur5e-seed 23` to the offline quickstart. [Demo runner](examples/mujoco_sim/verify_skill_transfer.py)

## How it works

1. **Turn the procedure into moves for the current scene.** One shared skill describes what to do. The runner uses live observations and the active arm’s settings to compute targets for that run.
2. **Execute through the station and check feedback.** The Rust station checks every move against its safety limits. During execution, the runner uses feedback to check that each critical step worked and that the task reached its intended outcome. [Safety invariants](docs/control-invariants.md)
3. **Learn when a skill bails out.** rua-replay records what happened in SQLite, restores the failed scene in a simulator twin, and tries recoveries. A successful recovery can become an arm-specific override after it passes replay with zero obstacle contacts, meets the task’s success conditions, and preserves performance on the original arm.

In the pick-and-place demo, **SO-101 is the source arm** and **UR5e is the receiving arm**. Both use live block, tray, and obstacle positions to calculate their waypoints. UR5e reuses the procedure with a learned jaw angle and a higher carry path. The runner checks the grasp before carrying the block and confirms it settled in the tray after release. [SO-101 settings](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/so101.yaml) · [UR5e override](examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml)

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

**UR5e camera benchmark.** On five matched layouts, raw Sol placed **2/5** blocks, either text-only skill placed **0/5**, and the callable UR5e skill placed **5/5** with zero obstacle contacts. A skill distilled from a camera-recorded recovery also passed **5/5** on a separate replay set. [Camera results and per-layout data](docs/benchmarks/README.md#ur5e-camera-benchmark)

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

To distill a recovery into an executable skill and verify it using live MuJoCo camera frames, follow the [camera skill walkthrough](examples/mujoco_sim/README.md#learn-an-executable-camera-skill).

To build on the example, [write your first skill](docs/write-a-skill.md). The tutorial walks through creating a draft, resolving a waypoint from a live observation, and wiring up replay and arm-specific overrides.

## Architecture and acknowledgments

- The **provider-neutral Python client** wraps station tools with memory and skill loading. Model adapters support OpenAI, Anthropic, and Gemini. [Python client guide](hebbian_rua/client/README.md)
- **MuJoCo** supplies the simulator plant and independent task scorer. The **Rust station** admits and executes motions through the same station interface used by the rest of the project. [Station control invariants](docs/control-invariants.md)

Built on [Hebbian RUA](https://github.com/Hebbian-Robotics/rua), which provides the Rust station runtime and SDKs. [MIT license](LICENSE)
