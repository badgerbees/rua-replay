import asyncio
import importlib
import io
from pathlib import Path

import pytest


def test_camera_foot_ignores_narrow_colour_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("mujoco")
    pytest.importorskip("PIL")
    fixture = Path(__file__).resolve().parents[1] / "examples/mujoco_sim"
    monkeypatch.syspath_prepend(str(fixture))
    vision = importlib.import_module("pick_place_vision")
    mask = np.zeros((480, 640), dtype=bool)
    mask[240:300, 388:521] = True
    expected = vision._table_foot(mask, "tray", 0, 0.049)
    mask[299, 600] = True
    mask[300, 512:518] = True
    assert vision._table_foot(mask, "tray", 0, 0.049) == pytest.approx(
        expected, abs=0.001
    )


def test_camera_lift_requires_a_block_near_the_expected_height(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("mujoco")
    pil_image = pytest.importorskip("PIL.Image")
    fixture = Path(__file__).resolve().parents[1] / "examples/mujoco_sim"
    monkeypatch.syspath_prepend(str(fixture))
    vision = importlib.import_module("pick_place_vision")
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)

    async def frame(name: str) -> bytes:
        assert name == vision.SIDE_CAMERA
        stream = io.BytesIO()
        pil_image.fromarray(pixels).save(stream, format="JPEG")
        return stream.getvalue()

    camera = vision.CameraObservations(frame)
    pixels[178:199, 220:244] = (222, 68, 16)
    pixels[280:307, 250:251] = (222, 68, 16)
    assert not asyncio.run(camera.block_at_height(0.20, -0.07, 0.075))
    pixels[280:304, 218:244] = (222, 68, 16)
    assert asyncio.run(camera.block_at_height(0.20, -0.07, 0.075))


def test_pick_place_score_requires_settled_release_and_remembers_contact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mujoco = pytest.importorskip("mujoco")
    fixture = Path(__file__).resolve().parents[1] / "examples/mujoco_sim"
    monkeypatch.syspath_prepend(str(fixture))
    pick = importlib.import_module("pick_place")
    spec = mujoco.MjSpec.from_file(str(fixture / "environment.xml"))
    layout = pick.PickPlaceLayout.seeded(12)
    layout.add_to(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    scorer = pick.PickPlaceScorer(model, data, layout)
    block = model.joint("task_block_free")
    position = data.qpos[int(block.qposadr[0]) : int(block.qposadr[0]) + 3]

    def advance() -> None:
        for _ in range(round(1 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            scorer.sample()

    advance()
    assert not scorer.score.placed

    position[:] = [0.205, 0.0, pick.OBSTACLE_TOP + 0.06]
    mujoco.mj_forward(model, data)
    advance()
    assert scorer.score.obstacle_contacts > 0
    contacts = scorer.score.obstacle_contacts

    position[:] = [*layout.tray, 0.055]
    speed = int(block.dofadr[0])
    data.qvel[speed : speed + 6] = 0
    mujoco.mj_forward(model, data)
    advance()
    assert scorer.score.placed
    assert scorer.score.obstacle_contacts == contacts
    assert not scorer.score.success


def test_twin_restores_recorded_block_pose_and_velocity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mujoco = pytest.importorskip("mujoco")
    fixture = Path(__file__).resolve().parents[1] / "examples/mujoco_sim"
    monkeypatch.syspath_prepend(str(fixture))
    pick = importlib.import_module("pick_place")
    spec = mujoco.MjSpec.from_file(str(fixture / "environment.xml"))
    pick.PickPlaceLayout.seeded(2).add_to(spec)
    model = spec.compile()
    source = mujoco.MjData(model)
    twin = mujoco.MjData(model)
    block = model.joint("task_block_free")
    qpos = int(block.qposadr[0])
    qvel = int(block.dofadr[0])
    source.qpos[qpos : qpos + 7] = [0.2, -0.065, 0.05, 0.0, 0.0, 0.0, 1.0]
    source.qvel[qvel] = 0.01

    encoded = pick.TwinSnapshot.capture(2, source).model_dump_json()
    snapshot = pick.TwinSnapshot.model_validate_json(encoded)
    with pytest.raises(ValueError, match="does not match"):
        snapshot.restore(0, model, twin)
    snapshot.restore(2, model, twin)
    assert twin.qpos.tolist() == pytest.approx(source.qpos.tolist())
    assert twin.qvel.tolist() == pytest.approx(source.qvel.tolist())
    assert twin.geom("task_block_geom").xpos.tolist() == pytest.approx(
        [0.2, -0.065, 0.05]
    )
