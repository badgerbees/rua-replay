import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

import numpy as np
from mujoco_runtime import mujoco
from pydantic import BaseModel, ConfigDict, FiniteFloat, JsonValue

BLOCK_HALF_SIZE = (0.012, 0.012, 0.014)
TRAY_HALF_WIDTH = 0.043
TRAY_FLOOR = 0.006
TRAY_RIM = 0.025
OBSTACLE_TOP = 0.034
OBSTACLE_POSITION = (0.205, 0.0, OBSTACLE_TOP / 2)
OBSTACLE_HALF_SIZE = (0.014, 0.012, OBSTACLE_TOP / 2)
SETTLE_SECONDS = 0.35


class TwinSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    qpos: list[FiniteFloat]
    qvel: list[FiniteFloat]
    ctrl: list[FiniteFloat]

    @classmethod
    def capture(cls, seed: int, data: mujoco.MjData) -> "TwinSnapshot":
        return cls(
            seed=seed,
            qpos=data.qpos.tolist(),
            qvel=data.qvel.tolist(),
            ctrl=data.ctrl.tolist(),
        )

    def restore(self, seed: int, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self.seed != seed or any(
            len(recorded) != len(live)
            for recorded, live in (
                (self.qpos, data.qpos),
                (self.qvel, data.qvel),
                (self.ctrl, data.ctrl),
            )
        ):
            raise ValueError("Snapshot does not match the pick-and-place fixture")
        data.qpos[:] = self.qpos
        data.qvel[:] = self.qvel
        data.ctrl[:] = self.ctrl
        mujoco.mj_forward(model, data)


@dataclass(frozen=True)
class PickPlaceLayout:
    block: tuple[float, float]
    tray: tuple[float, float]

    @classmethod
    def seeded(cls, seed: int) -> "PickPlaceLayout":
        random = Random(seed)
        return cls(
            (
                0.205 + random.uniform(-0.022, 0.022),
                -0.080 + random.uniform(-0.016, 0.016),
            ),
            (
                0.205 + random.uniform(-0.018, 0.018),
                0.085 + random.uniform(-0.014, 0.014),
            ),
        )

    def add_to(self, spec: mujoco.MjSpec) -> None:
        world = spec.worldbody
        block = world.add_body(
            name="task_block", pos=[*self.block, BLOCK_HALF_SIZE[2] + 0.002]
        )
        block.add_freejoint(name="task_block_free")
        block.add_geom(
            name="task_block_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=BLOCK_HALF_SIZE,
            mass=0.012,
            rgba=[0.95, 0.18, 0.07, 1],
            friction=[1.4, 0.01, 0.001],
        )
        world.add_geom(
            name="task_obstacle",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=OBSTACLE_POSITION,
            size=OBSTACLE_HALF_SIZE,
            rgba=[0.95, 0.75, 0.12, 1],
        )
        x, y = self.tray
        rim_thickness = 0.003
        world.add_geom(
            name="task_tray_floor",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, TRAY_FLOOR / 2],
            size=[TRAY_HALF_WIDTH + 2 * rim_thickness] * 2 + [TRAY_FLOOR / 2],
            rgba=[0.12, 0.49, 0.92, 1],
        )
        for axis in range(2):
            for side in (-1, 1):
                position = [x, y, TRAY_RIM / 2]
                position[axis] += side * (TRAY_HALF_WIDTH + rim_thickness)
                size = [TRAY_HALF_WIDTH + 2 * rim_thickness] * 2 + [TRAY_RIM / 2]
                size[axis] = rim_thickness
                world.add_geom(
                    name=f"task_tray_rim_{axis}_{side}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=position,
                    size=size,
                    rgba=[0.12, 0.49, 0.92, 1],
                )

    def observations(
        self, block: list[JsonValue], *, placed: bool
    ) -> dict[str, JsonValue]:
        return {
            "block_position_metres": block,
            "block_half_size_metres": list(BLOCK_HALF_SIZE),
            "tray_position_metres": [*self.tray, TRAY_FLOOR],
            "tray_inner_half_width_metres": TRAY_HALF_WIDTH,
            "tray_rim_height_metres": TRAY_RIM,
            "obstacle_position_metres": list(OBSTACLE_POSITION),
            "obstacle_half_size_metres": list(OBSTACLE_HALF_SIZE),
            "placed": placed,
        }


@dataclass(frozen=True)
class PickPlaceScore:
    placed: bool
    obstacle_contacts: int

    @property
    def success(self) -> bool:
        return self.placed and self.obstacle_contacts == 0


class PickPlaceScorer:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        layout: PickPlaceLayout,
        *,
        gripper_bodies: tuple[str, str] | None = None,
    ) -> None:
        self.data = data
        self.layout = layout
        self._block = int(model.geom("task_block_geom").id)
        self._obstacle = int(model.geom("task_obstacle").id)
        self._floor = int(model.geom("task_tray_floor").id)
        self._geom_body = model.geom_bodyid
        self._gripper_bodies = (
            {int(model.body(name).id) for name in gripper_bodies}
            if gripper_bodies is not None
            else set()
        )
        self.grasped = False
        self._arm_geoms = {
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] not in (0, model.geom_bodyid[self._block])
        }
        velocity = int(model.joint("task_block_free").dofadr[0])
        self._block_velocity = data.qvel[velocity : velocity + 6]
        self._settling_since: float | None = None
        self._previous_contacts: set[int] = set()
        self.score = PickPlaceScore(False, 0)

    def sample(self) -> None:
        contact_pairs = {
            frozenset((contact.geom1, contact.geom2))
            for contact in self.data.contact
            if contact.efc_address >= 0
        }
        contacts = {
            geom
            for geom in self._arm_geoms | {self._block}
            if frozenset((geom, self._obstacle)) in contact_pairs
        }
        total_contacts = self.score.obstacle_contacts + len(
            contacts - self._previous_contacts
        )
        self._previous_contacts = contacts
        block_contacts = {
            geom for pair in contact_pairs if self._block in pair for geom in pair
        }
        self.grasped = bool(self._gripper_bodies) and self._gripper_bodies <= {
            int(self._geom_body[geom]) for geom in block_contacts
        }
        position = self.data.geom_xpos[self._block]
        rotation = self.data.geom_xmat[self._block].reshape(3, 3)
        extent = np.abs(rotation) @ np.asarray(BLOCK_HALF_SIZE)
        inside = np.all(
            np.abs(position[:2] - self.layout.tray) + extent[:2] <= TRAY_HALF_WIDTH
        )
        quiet = (
            np.linalg.norm(self._block_velocity[:3]) < 0.015
            and np.linalg.norm(self._block_velocity[3:]) < 0.25
        )
        released = self._floor in block_contacts and not (
            block_contacts & self._arm_geoms
        )
        now = float(self.data.time)
        if not (inside and quiet and released):
            self._settling_since = None
        elif self._settling_since is None:
            self._settling_since = now
        placed = (
            self._settling_since is not None
            and now - self._settling_since >= SETTLE_SECONDS
        )
        self.score = PickPlaceScore(placed, total_contacts)

    def publish(self, path: Path, *, snapshot_seed: int | None = None) -> None:
        block: list[JsonValue] = [
            round(float(axis), 5) for axis in self.data.geom_xpos[self._block]
        ]
        payload: dict[str, object] = {
            **asdict(self.score),
            "success": self.score.success,
            "observations": self.layout.observations(block, placed=self.score.placed)
            | {"grasped": self.grasped},
        }
        if snapshot_seed is not None:
            payload["snapshot"] = TwinSnapshot.capture(
                snapshot_seed, self.data
            ).model_dump()
        content = json.dumps(payload)
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(path)
