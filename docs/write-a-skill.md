# Write your first skill

Start with a small task you can score in simulation. This tutorial drafts a
placement skill for the MuJoCo block-and-tray scene. You'll resolve its release
waypoint against two block-and-tray layouts, then see where to plug in an
executor and replay the skill. Start from the repository root after installing
the Python dependencies. To run the bundled station example, follow the
[quickstart](../README.md#quickstart).

## 1. Create a draft

Create the package directory with `mkdir -p .rua/skills/drafts/place_block_in_tray`.
The directory name and skill ID must match. Put these two files inside it.

**`skill.yaml`** defines when the skill can run, which observations it uses,
and what the scorer must see at the end. The XYZ offset is in metres.

```yaml
id: place_block_in_tray
description: Carry a grasped block over the obstacle and release it into the tray.
preconditions:
  - observation: grasped
    equals: true
  - observation: placed
    equals: false
parameters:
  tray_release:
    observation: tray_position_metres
    offset_metres: [0.0, 0.0, 0.025]
postconditions:
  - observation: placed
    equals: true
  - observation: grasped
    equals: false
```

**`procedure.md`** tells the executor how to use the binding and what feedback to check.

```markdown
1. Observe the tray and obstacle. Confirm the block is still grasped.
2. Preview a path above the obstacle. Recheck the grasp after the carry.
3. Move to the resolved `tray_release` waypoint and open the gripper.
4. Wait for the block to settle, then check that it is in the tray.
```

## 2. Check the bindings

Run this from the repository root. These sample observations use the same keys
as the simulator scorer. Moving the tray changes the resolved release point.

```sh
uv run --frozen python - <<'PY'
from hebbian_rua.skills import SkillRegistry

registry = SkillRegistry()
draft = registry.load("place_block_in_tray", verified=False)
for tray_x in (0.20, 0.23):
    observed = {
        "grasped": True,
        "placed": False,
        "tray_position_metres": [tray_x, 0.10, 0.02],
    }
    target = draft.compile(observed).parameters["tray_release"]
    print([round(value, 3) for value in target])
PY
```

The expected output is `[0.2, 0.1, 0.045]` followed by `[0.23, 0.1, 0.045]`.
Try setting `grasped` to `False` to see compilation reject an unmet precondition.

## 3. Replay and promote

For this draft, start each replay with the block already grasped. Save the
initial observations from each test scene. Your replay callback should restore
the matching scene, drive the candidate through station tools using current
observations, and return the independent simulator score. A model loop can
follow the Markdown procedure, and a local executor can implement the same
steps in code. Both send motions through the station.

Inside your async harness, connect your executor and scorer to the registry.
Here `initial_observations` maps scene IDs to their starting observations,
and `execute_and_score` is your async function for running one scene with the
compiled candidate.

```python
from hebbian_rua.skills import ReplayCase, ReplayResult, SkillRegistry

registry = SkillRegistry()
cases = [
    ReplayCase(scene_id, observed)
    for scene_id, observed in initial_observations.items()
]


async def replay(case, candidate):
    score = await execute_and_score(case.id, candidate)
    return ReplayResult(
        achieved=score.observations,
        success=score.success,
        obstacle_contacts=score.obstacle_contacts,
    )


await registry.verify("place_block_in_tray", cases, replay)
```

Every case must succeed, meet the declared postconditions, and finish with
zero obstacle contacts. The registry then moves the package to
`.rua/skills/verified/place_block_in_tray/`. Pass the registry to
`EpisodeRobotTools` as `skills=registry` and provide an
`interpret_observation` function that returns the keys used by the manifest.
The agent sees the skill ID and description in the catalog and gets the
procedure and resolved parameters when it calls `load_skill`.
[Working replay callback](../examples/mujoco_sim/evaluate_procedural.py) ·
[Run the bundled cross-arm replay](../README.md#quickstart)

## 4. Adapt the skill to another arm

If replay shows that the new gripper needs a different release height, keep the
common steps in `procedure.md` and propose an override. This example raises
the release point by 15 mm and asks the verifier to preview it with the jaws
at 0° yaw. Choose the offset and yaw using your station and simulator.

```python
from hebbian_rua.skills.package import EmbodimentOverride

override = EmbodimentOverride.model_validate(
    {
        "guidance": "Use a downward approach and 0° jaw yaw at release.",
        "parameters": {
            "tray_release": {
                "observation": "tray_position_metres",
                "offset_metres": [0.0, 0.0, 0.040],
            },
        },
        "clearance_checks": {"tray_release": 0.0},
    }
)
await registry.verify_embodiment(
    "place_block_in_tray", "ur5e", override, replay_on_both_arms
)
```

Your `replay_on_both_arms` callback receives the patched package. Preview its
resolved poses through the target station, replay on the target arm, and
rerun the original arm's regression cases with its original bindings. Return
`True` only if all checks pass. The registry then
writes `embodiments/ur5e.yaml` inside the verified package. Set
`embodiment="ur5e"` on the target arm's `EpisodeRobotTools` to load it.
[Bundled UR5e override](../examples/mujoco_sim/skills/verified/pick_and_place_obstacle/embodiments/ur5e.yaml) ·
[Cross-arm replay implementation](../examples/mujoco_sim/evaluate_morphology.py)
