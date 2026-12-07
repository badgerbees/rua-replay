import math
from collections.abc import Callable

from benchmark import Score
from pydantic import TypeAdapter

from hebbian_rua.client.contract.station_api import (
    GraspOrientation,
    NamedApproach,
    PoseProjection,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.llm.types import RobotToolCall
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import SkillPackage

_XYZ = TypeAdapter(tuple[float, float, float])


async def drive(
    session: EpisodeRobotTools, read: Callable[[], Score], skill: SkillPackage
) -> None:
    orientation = GraspOrientation(
        approach=NamedApproach.down, jaw_yaw_radians=math.pi / 2
    )
    arm = session.station.arm(session.arm)
    calls = 0

    async def tool(name: str, arguments: dict[str, object]) -> bool:
        nonlocal calls
        calls += 1
        observed = await session.observe()
        [result] = await session.execute(
            [RobotToolCall(f"replay-{calls}", name, arguments)],
            expected_revisions=observed.revisions,
        )
        return (
            not (result.is_error or result.halt or result.interrupted)
            and session.bailout is None
            and read().obstacle_contacts == 0
        )

    async def command(step: dict[str, object]) -> bool:
        return await tool("action_sequence", {"steps": [step]})

    async def move(xyz: tuple[float, float, float]) -> bool:
        preview = await arm.preview_pose(list(xyz), orientation)
        if (
            not isinstance(preview, PoseProjection)
            or not isinstance(preview.outcome, ProjectedPoseOutcome)
            or not preview.outcome.within_tolerance
        ):
            return False
        return await command(
            {
                "goal": {
                    "position_mm": [coordinate * 1_000 for coordinate in xyz],
                    "orientation": {"approach": "down", "jaw_yaw_degrees": 90},
                },
                "max_joint_speed_degrees_per_second": 20,
            }
        )

    if not await tool("load_skill", {"id": skill.manifest.id}):
        return
    for _ in range(2):
        if not await command({"gripper_opening": 0.45}):
            return
        observed = read().observations
        approach = _XYZ.validate_python(
            skill.compile(observed).parameters["block_approach"]
        )
        x, y, z = _XYZ.validate_python(observed["block_position_metres"])
        # WHY: The SO-101 jaw pads close 6 mm to the side of the tool frame.
        if not (
            await move((approach[0], approach[1] + 0.006, approach[2]))
            and await move((x, y + 0.006, z - 0.004))
            and await command({"gripper_opening": 0.0})
        ):
            return
        if not await move((approach[0], approach[1] + 0.006, approach[2])):
            return
        if read().observations.get("grasped") is True:
            break
    else:
        return

    for name in ("obstacle_clearance", "tray_approach", "tray_release"):
        target = skill.compile(read().observations).parameters[name]
        if not await move(_XYZ.validate_python(target)):
            return
        if read().observations.get("grasped") is not True:
            return
    if await command({"gripper_opening": 1.0}):
        retreat = skill.compile({**read().observations, "placed": False}).parameters
        await move(_XYZ.validate_python(retreat["tray_approach"]))
