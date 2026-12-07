import math
from collections.abc import Awaitable, Callable

from pick_place import PickPlaceLayout

from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
)
from hebbian_rua.client.station_client import StationClient


async def place_block(
    layout: PickPlaceLayout,
    move: Callable[[tuple[float, float], float], Awaitable[None]],
    gripper: Callable[[float], Awaitable[None]],
    *,
    parallel_jaw: bool = False,
) -> None:
    # WHY: The two pads meet off the tool-frame origin when gripping this block.
    grasp_xy = (layout.block[0], layout.block[1] + (0 if parallel_jaw else 0.006))
    lift = 0.085 if parallel_jaw else 0.06
    await gripper(0.45)
    await move(grasp_xy, lift)
    await move(grasp_xy, 0.014 if parallel_jaw else 0.008)
    await gripper(0.0)
    await move(grasp_xy, lift)
    await move(layout.tray, lift)
    if parallel_jaw:
        await move(layout.tray, 0.04)
    await gripper(1.0)


async def run_oracle(
    station: StationClient, layout: PickPlaceLayout, *, parallel_jaw: bool = False
) -> None:
    arm_name = await station.resolve_arm_name()
    arm = station.arm(arm_name)
    orientation = GraspOrientation(
        approach=NamedApproach.down, jaw_yaw_radians=math.pi / 2
    )
    async with station.holding_lease("MuJoCo pick-and-place oracle") as lease:
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                raise RuntimeError(
                    f"Oracle could not enable the arm: {enabled.outcome}"
                )
        moving = lease.arm(arm_name)

        async def move(xy: tuple[float, float], z: float) -> None:
            result = await moving.move_to_pose(
                [*xy, z],
                orientation,
                expected_revision=(await arm.state()).revision,
                max_joint_speed=0.7 if parallel_jaw else 0.35,
            )
            if not result.completed or result.was_limited:
                raise RuntimeError(f"Oracle move to {(*xy, z)} failed: {result}")

        async def gripper(opening: float) -> None:
            result = await moving.set_gripper(
                opening, expected_revision=(await arm.state()).revision
            )
            if not result.completed and not (
                opening == 0 and result.outcome == "stopped_short"
            ):
                raise RuntimeError(f"Oracle gripper action failed: {result.outcome}")

        await place_block(layout, move, gripper, parallel_jaw=parallel_jaw)
