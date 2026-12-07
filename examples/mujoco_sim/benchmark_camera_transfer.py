import asyncio
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cyclopts
from benchmark import PICK_PLACE_PROFILE, Score, score_episode
from camera_server import CAMERA_SOCKET_NAME
from pick_place import PickPlaceLayout
from pick_place_vision import CameraObservations, camera_frame
from pydantic import JsonValue, TypeAdapter

from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
    PoseProjection,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.llm.robot_tools import RobotTools
from hebbian_rua.client.llm.types import RobotToolCall
from hebbian_rua.client.station_client import StationClient
from hebbian_rua.memory import MemoryStore
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import SkillPackage, SkillRegistry

XYZ = TypeAdapter(tuple[float, float, float])
SKILL_ID = "pick_and_place_obstacle"
command_line = cyclopts.App(
    help="Compare camera and exact-state input to the same pick-and-place skill."
)
type Source = Literal["state", "camera"]
type Move = dict[str, object]


@dataclass(frozen=True)
class MotionProfile:
    yaw: float
    speed: float
    opening: float
    jaw_offset_y: float
    jaw_offset_z: float
    straight_carry: bool


MOTION = {
    "so101": MotionProfile(90, 20, 0.45, 0.006, -0.004, False),
    "ur5e": MotionProfile(0, 24, 0.65, 0.0, 0.0, True),
}


class PlacementStopped(RuntimeError):
    def __init__(
        self, detail: str, *, halt: bool = False, interrupted: bool = False
    ) -> None:
        super().__init__(detail)
        self.halt = halt
        self.interrupted = interrupted


class Placement:
    def __init__(
        self,
        session: EpisodeRobotTools,
        package: SkillPackage,
        profile: MotionProfile,
        scene: dict[str, JsonValue],
        exact_state: Callable[[], Score] | None,
        vision: CameraObservations,
    ) -> None:
        program = package.manifest.program
        if program is None:
            raise ValueError("The placement skill has no executable program")
        self.session = session
        self.package = package
        self.program = program
        self.profile = profile
        self.scene = scene
        self.exact_state = exact_state
        self.vision = vision
        self.arm = session.station.arm(session.arm)
        self.calls = 0
        self.attempts = 0

    async def tool(self, name: str, arguments: dict[str, object]) -> None:
        self.calls += 1
        current = await self.session.observe()
        [result] = await self.session.execute(
            [RobotToolCall(f"placement-{self.calls}", name, arguments)],
            expected_revisions=current.revisions,
        )
        if result.is_error or result.halt or result.interrupted:
            raise PlacementStopped(
                result.text[:250], halt=result.halt, interrupted=result.interrupted
            )
        if self.session.bailout is not None:
            raise PlacementStopped(self.session.bailout.reason)
        if self.exact_state is not None and self.exact_state().obstacle_contacts:
            raise PlacementStopped("Obstacle contact in state control")

    def pose(self, xyz: tuple[float, float, float]) -> Move:
        return {
            "goal": {
                "position_mm": [round(coordinate * 1_000, 2) for coordinate in xyz],
                "orientation": {
                    "approach": "down",
                    "jaw_yaw_degrees": self.profile.yaw,
                },
            },
            "max_joint_speed_degrees_per_second": self.profile.speed,
        }

    async def preview(self, position: tuple[float, float, float]) -> None:
        orientation = GraspOrientation(
            approach=NamedApproach.down, jaw_yaw_radians=math.radians(self.profile.yaw)
        )
        preview = await self.arm.preview_pose(list(position), orientation)
        if (
            not isinstance(preview, PoseProjection)
            or not isinstance(preview.outcome, ProjectedPoseOutcome)
            or not preview.outcome.within_tolerance
        ):
            raise PlacementStopped(f"Station preview refused target {position}")

    async def move(self, position: tuple[float, float, float]) -> None:
        await self.preview(position)
        await self.tool("action_sequence", {"steps": [self.pose(position)]})

    async def command(self, *steps: Move) -> None:
        await self.tool("action_sequence", {"steps": list(steps)})

    async def observe(self) -> None:
        scene = (
            self.exact_state().observations
            if self.exact_state is not None
            else await self.vision.table()
        )
        self.package.compile(scene)
        self.scene.clear()
        self.scene.update(scene)
        if self.session.skills is not None and self.session.active_skill is None:
            await self.tool("load_skill", {"id": self.package.manifest.id})

    def target(self, name: str) -> tuple[float, float, float]:
        return XYZ.validate_python(self.package.compile(self.scene).parameters[name])

    async def pick(self) -> float:
        x, y, z = XYZ.validate_python(self.scene["block_position_metres"])
        ax, ay, az = self.target(self.program.pickup_approach)
        offset_y = self.profile.jaw_offset_y
        approach = (ax, ay + offset_y, az)
        grasp = (x, y + offset_y, z + self.profile.jaw_offset_z)
        opened: Move = {"gripper_opening": self.profile.opening}
        closed: Move = {"gripper_opening": 0.0}
        if self.profile.straight_carry:
            lift = (x, y, self.target(self.program.lift_clearance)[2])
            grasp = (x, y, round(grasp[2] * 1_000) / 1_000)
            for position in (
                approach,
                grasp,
                lift,
                *(self.target(name) for name in self.program.transfer),
                self.target(self.program.release),
                self.target(self.program.retreat),
            ):
                await self.preview(position)
            await self.command(self.pose(approach), opened, self.pose(grasp), closed)
            await self.command(self.pose(lift))
            return lift[2]
        await self.command(opened)
        await self.move(approach)
        await self.move(grasp)
        await self.command(closed)
        await self.move(approach)
        return approach[2]

    async def verify_lift(self, lift_height: float) -> bool:
        x, y, z = XYZ.validate_python(self.scene["block_position_metres"])
        if self.exact_state is None:
            holding = await self.vision.block_at_height(x, y, lift_height)
            on_table = not holding and await self.vision.block_at_height(x, y, z)
        else:
            observed = self.exact_state().observations
            height = XYZ.validate_python(observed["block_position_metres"])[2]
            holding = observed["grasped"] is True and height > z + 0.010
            on_table = not holding and height <= z + 0.020
        self.scene["grasped"] = holding
        if not holding and not on_table:
            raise PlacementStopped(
                "Block could not be confirmed on the table after the missed lift"
            )
        return holding

    async def place(self) -> None:
        transfer = [self.target(name) for name in self.program.transfer]
        release = self.target(self.program.release)
        retreat = self.target(self.program.retreat)
        opened: Move = {"gripper_opening": 1.0}
        if self.profile.straight_carry:
            await self.command(
                *(self.pose(target) for target in transfer), self.pose(release), opened
            )
        else:
            await self.move(self.target(self.program.lift_clearance))
            for target in transfer:
                await self.move(target)
            await self.move(release)
            await self.command(opened)
        await self.move(retreat)

    async def verify_place(self) -> None:
        await asyncio.sleep(0.5)
        tx, ty, _ = XYZ.validate_python(self.scene["tray_position_metres"])
        if self.exact_state is None:
            placed = await self.vision.placed(tx, ty)
        else:
            placed = self.exact_state().placed
        self.scene["placed"] = placed
        self.scene["grasped"] = False
        if not placed:
            raise PlacementStopped("Placement was not confirmed")

    async def run(self) -> None:
        for attempt in range(1, self.package.manifest.bailout.consecutive_failures + 1):
            self.attempts = attempt
            await self.observe()
            holding = await self.verify_lift(await self.pick())
            await self.session.record_grasp_check(holding)
            if holding:
                await self.place()
                await self.verify_place()
                if not all(
                    item.matches(self.scene)
                    for item in self.package.manifest.postconditions
                ):
                    raise PlacementStopped(
                        "The camera did not confirm the skill postconditions"
                    )
                return
        raise PlacementStopped("Grasp verification failed twice")


async def trial(
    binary: Path, profile: Path, arm_name: str, seed: int, source: Source
) -> dict[str, object]:
    registry = SkillRegistry(Path(__file__).with_name("skills"))
    package = registry.load(SKILL_ID, embodiment=arm_name)
    with TemporaryDirectory(prefix="rua-camera-") as directory:
        work = Path(directory)
        store = MemoryStore(work / "memory.sqlite3")
        session: EpisodeRobotTools | None = None
        placement: Placement | None = None
        detail: str | None = None

        async def run(
            station: StationClient, _layout: PickPlaceLayout, read: Callable[[], Score]
        ) -> None:
            nonlocal session, placement, detail
            arm = station.arm(await station.resolve_arm_name())
            async with station.holding_lease("Camera transfer benchmark") as lease:
                if (await arm.state()).mode != ArmMode.holding and not (
                    await arm.enable()
                ).completed:
                    raise RuntimeError("The simulated arm did not enable")
                scene: dict[str, JsonValue] = {}
                session = EpisodeRobotTools(
                    RobotTools(station, lease, arm.name),
                    store,
                    task=SKILL_ID,
                    workspace=arm_name,
                    skills=registry,
                    embodiment=arm_name,
                    interpret_observation=lambda _: dict(scene),
                    obstacle_contacts=(lambda: read().obstacle_contacts)
                    if source == "state"
                    else None,
                )
                vision = CameraObservations(
                    partial(camera_frame, work / "station" / CAMERA_SOCKET_NAME)
                )
                placement = Placement(
                    session,
                    package,
                    MOTION[arm_name],
                    scene,
                    read if source == "state" else None,
                    vision,
                )
                try:
                    await placement.run()
                except (PlacementStopped, ValueError) as error:
                    detail = str(error)

        score = await score_episode(
            binary, seed, run, profile=profile, work_directory=work
        )
        assert placement is not None
        assert session is not None
        success = (
            detail is None
            and score.success
            and all(
                condition.matches(score.observations)
                for condition in package.manifest.postconditions
            )
        )
        await session.finish(success=success)
        return {
            "arm": arm_name,
            "seed": seed,
            "observation_source": source,
            "detail": detail,
            "attempts": placement.attempts,
            "success": success,
            "placed": score.placed,
            "obstacle_contacts": score.obstacle_contacts,
            "skill_bailout": session.bailout is not None,
        }


@command_line.default
async def main(
    *,
    station_binary: Path,
    ur5e_profile: Path,
    source: Literal["state", "camera", "both"] = "both",
    held_out: bool = False,
) -> int:
    sources: tuple[Source, ...] = ("state", "camera") if source == "both" else (source,)
    arms = {
        "so101": (PICK_PLACE_PROFILE, range(10, 20) if held_out else (13,)),
        "ur5e": (ur5e_profile, range(20, 25) if held_out else (22,)),
    }

    async def arm_trials(
        arm: str, profile: Path, seeds: range | tuple[int, ...]
    ) -> bool:
        passed = True
        for seed in seeds:
            for mode in sources:
                result = await trial(station_binary, profile, arm, seed, mode)
                print(json.dumps(result), flush=True)
                passed &= result["success"] is True
        return passed

    results = await asyncio.gather(
        *(arm_trials(arm, profile, seeds) for arm, (profile, seeds) in arms.items())
    )
    return 0 if all(results) else 1


if __name__ == "__main__":
    command_line()
