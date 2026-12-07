# MuJoCo fixtures and skill verification

The simulator implements the same station interface used by physical arms. It supplies joint measurements, actuator feedback, and local overview and wrist cameras. The station still admits each motion. See the [simulation guide](../../docs/simulation.md) and [simulator adapter contract](../../docs/simulators.md).

## Pick-and-place benchmark

The scene contains an orange block, a blue tray, and a yellow obstacle. A seeded layout shifts the block and tray. The independent scorer requires the block to settle inside the tray after release. It counts distinct obstacle contact starts between the obstacle and the arm or block.

- SO-101 uses the pinned model installed by source setup. Its simulated arm stays parked until enable to keep startup timing from changing the scene.
- UR5e uses the pinned MuJoCo Menagerie model and a simulated parallel gripper. `prepare_ur5e.py` writes the simulator assets and a station profile. The station checks conservative link and finger-sweep volumes.
- The [shared skill](skills/verified/pick_and_place_obstacle/) supplies the procedure and task conditions. Each embodiment reference supplies only its own grounding. The station verifies motion against the live scene.

### Offline verification and video

Prepare the source and assets using the [repository quickstart](../../README.md#quickstart). These commands run without a model provider.

```sh
uv run --frozen python examples/mujoco_sim/verify_skill_transfer.py \
  --station-binary target/debug/hebbian-rua-server \
  --ur5e-profile .cache/ur5e/ur5e.toml
```

Add `--video-dir .rua/demos` to record and encode both scored runs. Video export requires FFmpeg with H.264 encoding and an offscreen MuJoCo renderer. On headless Linux, install OSMesa for the default software renderer. The recorder captures joint and object positions as the station executes. Rendering takes place after scoring.

`benchmark.py` runs the scripted reachability oracle without loading a skill. Use `--seed` for every layout to check. For UR5e, pass `--profile .cache/ur5e/ur5e.toml --parallel-jaw`.

### Camera-driven skill transfer

The benchmark runs the bundled skill on SO-101 and UR5e using the verified
waypoint bindings for each arm. After a missed lift, the runner takes a fresh
observation and retries once if it can confirm the block is back on the
table. A station refusal, fault, or uncertain block location stops the run.

```sh
uv run --frozen python examples/mujoco_sim/benchmark_camera_transfer.py \
  --station-binary target/debug/hebbian-rua-server \
  --ur5e-profile .cache/ur5e/ur5e.toml \
  --source both --held-out
```

`--source both` runs the same procedure with exact simulator state and with camera
input. The camera runner uses calibrated JPEGs to locate the colored objects
and check lift and placement. It gets motion feedback from the station.
The independent physics scorer uses object state and contacts after the run
to determine success in both modes. Remove `--held-out` for a two-layout
smoke test. With it, each input runs the original evaluation layouts, SO-101
seeds 10–19 and UR5e seeds 20–24.
Each JSON row reports the pickup attempts, placement outcome, and obstacle
contacts. Both modes run without a model provider.

### Camera-driven model comparison

Run the same GPT-6.2 Sol actor on UR5e with raw RUA tools, the original SO-101
skill, or the UR5e adaptation. The three conditions share camera inputs,
the station tool catalog, and a turn limit. Only the skill guidance changes.
The first explicit gripper close is replaced with an open-jaw command on
seeds 51 and 53 to test recovery. Seeds 50, 52, and 54 use ordinary physics.
The MuJoCo scorer grades placement and obstacle contacts independently.

```sh
uv run --frozen python examples/mujoco_sim/evaluate_camera_transfer.py \
  --station-binary target/debug/hebbian-rua-server \
  --ur5e-profile .cache/ur5e/ur5e.toml \
  --work-directory .rua/camera-actor
```

Add `--preflight` to check the camera observations and first-close injection
without an API key. The paid run uses `OPENAI_API_KEY`. Each result records
wall time including model calls, time to scored placement when observed,
close attempts after the first as retries, obstacle contacts, and
receipt-based cost. A trial that never commands a close still reports
whether its fault was scheduled and actually injected.

Add `--condition executor` to run Sol with `run_verified_skill` on the same
layouts. The tool accepts the verified pick-and-place skill ID and runs the
camera-driven procedure locally through the UR5e station. It verifies the
lift and starts the carry within one call, and reports placement or a
failure reason to the model. The executable condition uses the prepared
UR5e simulator profile. Use a fresh work directory for this run. Combining
`--condition executor` with `--preflight` exercises the tool without API calls.

### Learn an executable camera skill

The placement runner reads `manifest.program` from a skill package. The program
names the pickup and lift bindings, an ordered list of transfer waypoints, and
the release and retreat bindings. It resolves those bindings from the current
camera scene. The runner owns lift verification, the bounded retry, and the
final camera check. The Rust station admits each motion.

Use the same benchmark command above for this workflow. Keep the skills in a
local catalog with `--skill-directory .rua/camera-skills` for steps 2–4.

1. Run `--condition executor --preflight` with the bundled skill. Copy the
   `episode` from a successful row with `first_miss_injected: true`.
2. Add `--distill-episode <episode>` with the same work directory. GPT-6 Luna
   reads the recorded grasp checks and recovery and writes a draft to the local
   catalog. This step uses the configured API and records its spend separately.
3. Run `--verify-draft <draft-id>`. The candidate runs from live camera frames
   on UR5e seeds 55–59, with a first-grasp miss on 56 and 58. The independent
   simulator scorer must confirm placement, the declared postconditions, and
   zero obstacle contacts on every layout before the catalog promotes it.
4. Run `--condition executor --preflight --skill-id <draft-id>` to execute the
   promoted skill. For the model-driven comparison, omit `--preflight` and use
   a fresh work directory.

Preflight and promotion replay run locally. This program format covers the
calibrated pick-and-place fixture and its camera observations.

### Recovery and promotion

When skill use bails out, a simulator snapshot preserves joint positions, object poses, and velocities. Recovery workers restore separate twins, explore candidate motions through the station, and retain successful collision-free traces as distillation evidence.

An embodiment draft must pass station previews, replay the source failure successfully, meet the skill postconditions, and preserve collision-free SO-101 regression results. The promotion check on SO-101 runs with fresh observations and measured grasp verification. The archived-command replay tool is useful for diagnostics.

UR5e v3 uses `execute_skill_placement` to resolve the observed block and tray, check the lifted block, and begin transfer within one tool call. This avoids losing the simulated grasp while waiting for another model response.

### Evaluation entry points

| Command | Purpose |
| --- | --- |
| `evaluate_procedural.py` | Compare raw and skill-guided actors on matched layouts |
| `qualify_twin.py` | Restore a failed scene and qualify twin recoveries |
| `evaluate_hybrid.py` | Compare escalation after a skill bailout |
| `evaluate_morphology.py` | Qualify an embodiment override and compare cross-arm transfer |

Each command has a `--help` page. Provider-backed evaluations use separate training and held-out layouts and record usage receipts by phase in the local benchmark workspace. [Published benchmark methodology](../../docs/benchmarks/README.md)
