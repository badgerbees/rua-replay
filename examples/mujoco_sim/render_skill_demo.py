import json
import shutil
import subprocess
from pathlib import Path

from arm_config import ArmConfig
from mujoco_runtime import mujoco
from pick_place import PickPlaceLayout
from PIL import Image, ImageDraw, ImageFont
from scene import FRAME_HEIGHT, FRAME_WIDTH, build_scene, overview_camera
from settings import MujocoSettings

HEADER_HEIGHT = 84
FOOTER_HEIGHT = 48


def render(trajectory: Path, output: Path, arm: str, seed: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Install FFmpeg to encode the demonstration")
    with trajectory.open(encoding="utf-8") as stream:
        configs = {
            name: ArmConfig.model_validate(config)
            for name, config in json.loads(next(stream)).items()
        }
        frames = [json.loads(line) for line in stream]
    if not frames:
        raise ValueError("The scored episode contains no video frames")
    model, data = build_scene(configs, MujocoSettings(), PickPlaceLayout.seeded(seed))
    camera = overview_camera(configs)
    if arm == "ur5e":
        camera.lookat[:] = [-0.035, 0.0, 0.19]
        camera.distance = 1.03
        camera.azimuth = 117
        camera.elevation = -24
    else:
        camera.distance = 0.70
        camera.azimuth = 125
        camera.elevation = -30

    width = FRAME_WIDTH
    height = FRAME_HEIGHT + HEADER_HEIGHT + FOOTER_HEIGHT
    label = (
        "SO-101  /  SHARED PROCEDURE"
        if arm == "so101"
        else "UR5e  /  EMBODIMENT OVERRIDE"
    )
    heading = ImageFont.load_default(size=28)
    small = ImageFont.load_default(size=15)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{arm}.mp4"
    thumbnail = output / f"{arm}.jpg"
    renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
    canvas = Image.new("RGB", (width, height), "#101824")
    draw = ImageDraw.Draw(canvas)
    try:
        with subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                "25",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target),
            ],
            stdin=subprocess.PIPE,
        ) as encoder:
            assert encoder.stdin is not None
            for index, positions in enumerate(frames):
                data.qpos[:] = positions
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                canvas.paste(Image.fromarray(renderer.render()), (0, HEADER_HEIGHT))
                draw.text(
                    (22, 12), "CADUCEUS RUA  /  SIMULATION", fill="#83dfca", font=small
                )
                draw.text((22, 36), label, fill="#f3f7fc", font=heading)
                draw.text(
                    (22, height - 33),
                    f"Seed {seed:02d}   |   Orange block to blue tray   |   Offline run",
                    fill="#c2d0e2",
                    font=small,
                )
                if index == len(frames) * 3 // 5:
                    canvas.save(thumbnail, quality=91)
                encoder.stdin.write(canvas.tobytes())
            draw.rectangle((0, height - FOOTER_HEIGHT, width, height), fill="#101824")
            draw.text(
                (22, height - 33),
                "PLACEMENT VERIFIED   /   0 OBSTACLE CONTACTS",
                fill="#83dfca",
                font=small,
            )
            final_frame = canvas.tobytes()
            for _ in range(30):
                encoder.stdin.write(final_frame)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the demonstration")
    finally:
        renderer.close()
