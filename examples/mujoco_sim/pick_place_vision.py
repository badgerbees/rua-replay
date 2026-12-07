import asyncio
import io
import json
import math
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy as np
from pick_place import (
    BLOCK_HALF_SIZE,
    OBSTACLE_HALF_SIZE,
    TRAY_FLOOR,
    TRAY_HALF_WIDTH,
)
from PIL import Image
from pydantic import JsonValue

TABLE_CAMERA = "task_table"
SIDE_CAMERA = "task_side"
TABLE_POSITION = (0.73, 0.0, 0.43)
TABLE_ANGLE = math.atan2(TABLE_POSITION[2] - 0.025, TABLE_POSITION[0] - 0.205)
TABLE_AXES = (0, 1, 0, -math.sin(TABLE_ANGLE), 0, math.cos(TABLE_ANGLE))
SIDE_POSITION = (0.82, 0.0, 0.115)
TABLE_FOV = 31.0
SIDE_FOV = 34.0


class PerceptionError(ValueError):
    pass


async def camera_frame(socket: Path, name: str) -> bytes:
    try:
        async with asyncio.timeout(8):
            reader, writer = await asyncio.open_unix_connection(socket)
            try:
                writer.write(json.dumps({"camera": name}).encode() + b"\n")
                await writer.drain()
                header = json.loads(await reader.readline())
                if not isinstance(header, dict):
                    raise PerceptionError("Invalid camera response")
                size = header.get("bytes")
                if not isinstance(size, int) or not 1 <= size <= 2_000_000:
                    raise PerceptionError(
                        header.get("error", "Invalid camera frame size")
                    )
                return await reader.readexactly(size)
            finally:
                writer.close()
                await writer.wait_closed()
    except (OSError, TimeoutError, EOFError, ValueError) as error:
        raise PerceptionError(f"{name}: {error}") from error


def _rgb(jpeg: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        with Image.open(io.BytesIO(jpeg)) as image:
            red, green, blue = np.moveaxis(
                np.asarray(image.convert("RGB"), dtype=float), 2, 0
            )
    except OSError as error:
        raise PerceptionError("Could not decode the camera frame") from error
    return red, green, blue


def _pixel_scale(height: int, fovy: float, depth: float) -> float:
    return 2 * depth * math.tan(math.radians(fovy / 2)) / height


def _orange(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    return (
        (red > 65) & (red > 1.55 * green) & (green > 1.12 * blue) & (red > 2.0 * blue)
    )


def _table_plane(
    shape: tuple[int, int], height: float
) -> tuple[np.ndarray, np.ndarray]:
    rows, columns = shape
    pixel = _pixel_scale(rows, TABLE_FOV, 1)
    up = (rows / 2 - np.arange(rows) - 0.5)[:, None] * pixel
    right = (np.arange(columns) + 0.5 - columns / 2) * pixel
    sin, cos = math.sin(TABLE_ANGLE), math.cos(TABLE_ANGLE)
    depth = (TABLE_POSITION[2] - height) / (sin - up * cos)
    x = TABLE_POSITION[0] - depth * (cos + up * sin)
    return np.broadcast_to(x, shape), depth * right


def _table_foot(
    mask: np.ndarray, name: str, floor: float, half_depth: float
) -> tuple[float, float]:
    counts = np.count_nonzero(mask, axis=1)
    rows = np.flatnonzero(counts >= max(6, counts.max() * 0.5))
    if len(rows) < 4:
        raise PerceptionError(f"{name} was not visible")
    # WHY: The nearest face projects below the top face. Project its bottom edge
    # onto the support plane, then remove the known half-depth of the object.
    row = int(rows[-1])
    world_x, world_y = _table_plane(mask.shape, floor)
    y = world_y[row, mask[row]]
    return float(world_x[row, 0]) - half_depth, float(np.median(y))


class CameraObservations:
    def __init__(self, capture: Callable[[str], Awaitable[bytes]]) -> None:
        self.capture = capture

    async def table(self) -> dict[str, JsonValue]:
        red, green, blue = _rgb(await self.capture(TABLE_CAMERA))
        x, y = _table_plane(red.shape, 0.025)
        work_area = (x > 0.14) & (x < 0.28)
        orange = _orange(red, green, blue)
        blue_tray = (blue - red > 76) & (blue > 2.65 * red) & (green > 1.5 * red)
        yellow = (
            (green > 70)
            & (red > 0.92 * green)
            & (red < 1.52 * green)
            & (green > 1.9 * blue)
        )
        bx, by = _table_foot(orange & work_area, "block", 0, BLOCK_HALF_SIZE[0])
        tx, ty = _table_foot(
            blue_tray & (y > 0.025) & (x > 0.11) & (x < 0.30),
            "tray",
            0,
            TRAY_HALF_WIDTH + 0.006,
        )
        ox, oy = _table_foot(
            yellow & work_area & (np.abs(y) < 0.026),
            "obstacle",
            0,
            OBSTACLE_HALF_SIZE[0],
        )
        return {
            "block_position_metres": [bx, by, BLOCK_HALF_SIZE[2]],
            "tray_position_metres": [tx, ty, TRAY_FLOOR],
            "obstacle_position_metres": [ox, oy, OBSTACLE_HALF_SIZE[2]],
            "placed": False,
            "grasped": False,
        }

    async def block_at_height(
        self, forward: float, left: float, expected_height: float
    ) -> bool:
        red, green, blue = _rgb(await self.capture(SIDE_CAMERA))
        height, width = red.shape
        scale = _pixel_scale(height, SIDE_FOV, SIDE_POSITION[0] - forward)
        expected_u = width / 2 + (left - SIDE_POSITION[1]) / scale
        expected_v = height / 2 - (expected_height - SIDE_POSITION[2]) / scale
        columns = np.abs(np.arange(width) + 0.5 - expected_u) < 0.027 / scale
        rows = np.abs(np.arange(height) + 0.5 - expected_v) < 0.023 / scale
        orange = _orange(red, green, blue)[rows, :][:, columns]
        # WHY: JPEG fringes near the arm can match isolated orange pixels.
        count = np.count_nonzero(orange, axis=1)
        return bool(np.count_nonzero(count >= 0.005 / scale) >= 0.009 / scale)

    async def placed(self, tray_x: float, tray_y: float) -> bool:
        red, green, blue = _rgb(await self.capture(TABLE_CAMERA))
        x, y = _table_foot(
            _orange(red, green, blue), "released block", TRAY_FLOOR, BLOCK_HALF_SIZE[0]
        )
        return (
            max(abs(x - tray_x), abs(y - tray_y))
            <= TRAY_HALF_WIDTH - BLOCK_HALF_SIZE[0]
        )
