import io
import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import cyclopts
from arm_config import ArmConfig, load_model_asset, load_station_arms
from camera_server import CAMERA_SOCKET_NAME, CameraServer
from mujoco_runtime import mujoco
from pick_place import PickPlaceLayout, PickPlaceScorer, TwinSnapshot
from pick_place_vision import SIDE_CAMERA, TABLE_CAMERA
from PIL import Image
from scene import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    command_delay_seconds,
    overview_camera,
    scene_name,
)
from settings import MujocoSettings
from sim_plant import PlantArm, serve_plants

CLI_HELP = """Development fixture for plant transport, control and camera validation.

Start the station with a simulation profile, then run this fixture with the
same socket directory. It supplies one overview and each arm's
wrist camera. Users own their simulator; see docs/simulators.md for the public
adapter contract.
"""

command_line = cyclopts.App(help=CLI_HELP)


@contextmanager
def capture_trajectory(
    path: Path | None, configs: dict[str, ArmConfig], data: mujoco.MjData
) -> Generator[Callable[[], None]]:
    if path is None:
        yield lambda: None
        return
    with path.open("x", encoding="utf-8", buffering=1) as stream:
        header = {
            name: config.model_dump(mode="json") for name, config in configs.items()
        }
        stream.write(json.dumps(header) + "\n")
        frame = -1

        def record() -> None:
            nonlocal frame
            current = int(data.time * 25)
            while frame < current:
                frame += 1
                stream.write(json.dumps(data.qpos.tolist()) + "\n")

        yield record


@command_line.default
def main(
    socket_directory: Path,
    *,
    timestep_seconds: float | None = None,
    pick_place_seed: int | None = None,
    score_file: Path | None = None,
    initial_state: Path | None = None,
    capture_state: bool = False,
    trajectory: Path | None = None,
) -> None:
    if (pick_place_seed is None) != (score_file is None):
        raise ValueError("Use --pick-place-seed and --score-file together")
    if (initial_state is not None or capture_state or trajectory is not None) and (
        pick_place_seed is None
    ):
        raise ValueError("Simulator capture requires a pick-and-place seed")
    configs = load_station_arms(socket_directory)
    settings = (
        MujocoSettings()
        if timestep_seconds is None
        else MujocoSettings(timestep_seconds=timestep_seconds)
    )
    layout = (
        PickPlaceLayout.seeded(pick_place_seed) if pick_place_seed is not None else None
    )
    if layout is not None and len(configs) != 1:
        raise ValueError("The pick-and-place fixture requires one arm")
    model, data = build_scene(configs, settings, layout)
    if initial_state is not None:
        assert pick_place_seed is not None
        TwinSnapshot.model_validate_json(initial_state.read_bytes()).restore(
            pick_place_seed, model, data
        )
    scorer = None
    task_cameras: dict[str, str] = {}
    if layout is not None:
        task_cameras = {TABLE_CAMERA: TABLE_CAMERA, SIDE_CAMERA: SIDE_CAMERA}
        arm = next(iter(configs))
        left, right = load_model_asset(configs[arm].urdf).gripper_bodies
        scorer = PickPlaceScorer(
            model,
            data,
            layout,
            gripper_bodies=(
                scene_name(arm, left),
                scene_name(arm, right),
            ),
        )
        if initial_state is not None:
            scorer.sample()
    renderer: mujoco.Renderer | None = None

    # Each arm's wrist camera rides on its gripper: "wrist" for one arm,
    # "<arm>_wrist" for several. The scene names it "<arm>_wrist".
    wrist_cameras = {
        WRIST_CAMERA_NAME
        if len(configs) == 1
        else scene_name(arm, WRIST_CAMERA_NAME): scene_name(arm, WRIST_CAMERA_NAME)
        for arm in configs
    }

    camera_views: dict[str, mujoco.MjvCamera | str] = {
        "overview": overview_camera(configs),
        **wrist_cameras,
        **task_cameras,
    }

    def render(camera: str) -> bytes:
        nonlocal renderer
        # Created on first use, on this thread, which owns the GL context.
        if renderer is None:
            renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
        renderer.update_scene(data, camera=camera_views[camera])
        flags = renderer.scene.flags
        reflection = mujoco.mjtRndFlag.mjRND_REFLECTION
        previous = bool(flags[reflection])
        try:
            if camera in task_cameras:
                flags[reflection] = False
            pixels = renderer.render()
        finally:
            flags[reflection] = previous
        encoded = io.BytesIO()
        Image.fromarray(pixels).save(encoded, format="JPEG", quality=85)
        return encoded.getvalue()

    cameras = CameraServer(
        socket_directory / CAMERA_SOCKET_NAME,
        sorted(camera_views),
        render,
    )
    arms = {}
    for arm, config in configs.items():
        if config.sim_plant is None:
            raise ValueError(f"{arm}: station did not configure a simulator plant")
        scene_joints = [scene_name(arm, name) for name in config.station.joint_names]
        gripper = (
            scene_name(arm, settings.gripper_joint)
            if config.simulation_model.gripper_force_fraction is not None
            else None
        )
        arms[arm] = PlantArm(
            joint_names=scene_joints,
            controller_joint_names=config.driven_joints,
            actuator_names=scene_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            reported_load_percent_per_radian_of_lead=config.reported_load_percent_per_radian_of_lead,
            command_delay_seconds=command_delay_seconds(model, arm),
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )

    def after_step() -> None:
        record_frame()
        if scorer is not None and score_file is not None:
            scorer.publish(
                score_file, snapshot_seed=pick_place_seed if capture_state else None
            )
        cameras.serve_pending()

    try:
        with capture_trajectory(trajectory, configs, data) as record_frame:
            serve_plants(
                model,
                data,
                arms,
                socket_directory,
                after_step=after_step,
                after_substep=scorer.sample if scorer is not None else None,
                park_until_powered=(
                    layout is not None
                    and initial_state is None
                    and any(
                        config.reported_load_percent_per_radian_of_lead is not None
                        for config in configs.values()
                    )
                ),
            )
    finally:
        cameras.close()
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    command_line()
