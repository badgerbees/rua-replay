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
