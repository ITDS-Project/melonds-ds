"""
DSi camera support tests.
"""

from __future__ import annotations

from ctypes import c_int32
from itertools import pairwise, repeat
from pathlib import Path
from typing import override

import pytest
from libretro import PillowCameraDriver, Session
from libretro.ctypes import TypedFunctionPointer
from PIL import Image

from melondsds import SessionFactory
from melondsds.libnds import read_demo_console

type Color = tuple[int, int, int]

DS_CONSOLE = 0
DSI_CONSOLE = 1

DS = {
    "melonds_console_mode": "ds",
    "melonds_boot_mode": "direct",
    "melonds_sysfile_mode": "builtin",
}
DSI = {"melonds_console_mode": "dsi", "melonds_boot_mode": "direct"}

CAMERA_SIZE = (640, 480)
PREVIEW_WIDTH = 256
PREVIEW_HEIGHT = 192

RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
WHITE = (255, 255, 255)
NEUTRAL_GRAY = (64, 64, 64)

COLOR_TOLERANCE = 12

QUADRANT_CENTERS = (
    (PREVIEW_WIDTH // 4, PREVIEW_HEIGHT // 4),
    (PREVIEW_WIDTH * 3 // 4, PREVIEW_HEIGHT // 4),
    (PREVIEW_WIDTH // 4, PREVIEW_HEIGHT * 3 // 4),
    (PREVIEW_WIDTH * 3 // 4, PREVIEW_HEIGHT * 3 // 4),
)

FRAMES = 60
RETRY_FRAMES = 240
MIN_RETRY_GAP = 15


# Emulates a camera that kinda sucks (doesn't init immediately)
class FlakyCameraDriver(PillowCameraDriver):
    def __init__(self, color: Color, failures: int) -> None:
        super().__init__(repeat(Image.new("RGB", CAMERA_SIZE, color)))
        self.failures = failures
        self.frame = 0
        self.attempts: list[int] = []

    @override
    def start(self) -> bool:
        self.attempts.append(self.frame)
        if len(self.attempts) <= self.failures:
            return False

        return super().start()


def solid_camera(color: Color) -> PillowCameraDriver:
    return PillowCameraDriver(repeat(Image.new("RGB", CAMERA_SIZE, color)))


def console_type(emulator: Session) -> int:
    probe = emulator.get_proc_address("melondsds_get_console_type", TypedFunctionPointer[c_int32, []])
    assert probe is not None
    return probe()


def preview_colors(emulator: Session) -> tuple[Color, ...]:
    screenshot = emulator.video.screenshot()
    assert screenshot is not None
    assert (screenshot.width, screenshot.height) == (PREVIEW_WIDTH, PREVIEW_HEIGHT * 2)

    image = Image.frombytes("RGBA", (screenshot.width, screenshot.height), bytes(screenshot.data)).convert("RGB")
    return tuple(image.getpixel(point) for point in QUADRANT_CENTERS)


def assert_preview(emulator: Session, *expected: Color) -> None:
    actual = preview_colors(emulator)
    assert actual == tuple(pytest.approx(color, abs=COLOR_TOLERANCE) for color in expected)


@pytest.mark.periph_camera
@pytest.mark.filterwarnings("error")
def test_camera_lifecycle(session: SessionFactory, periph_camera: Path) -> None:
    camera = solid_camera(RED)

    with session(periph_camera, camera=camera, options=DSI) as emulator:
        assert console_type(emulator) == DSI_CONSOLE
        assert not camera.started

        for _ in range(FRAMES):
            emulator.run()

        assert camera.started

    assert not camera.started


@pytest.mark.periph_camera
def test_runs_without_camera_driver(session: SessionFactory, periph_camera: Path) -> None:
    with session(periph_camera, camera=None, options=DSI) as emulator:
        assert console_type(emulator) == DSI_CONSOLE

        for _ in range(FRAMES):
            emulator.run()

        assert any("A to swap" in line for line in read_demo_console(emulator))
        assert_preview(emulator, *repeat(NEUTRAL_GRAY, 4))


@pytest.mark.periph_camera
def test_ds_mode_ignores_camera(session: SessionFactory, periph_camera: Path) -> None:
    camera = solid_camera(RED)

    with session(periph_camera, camera=camera, options=DS) as emulator:
        assert console_type(emulator) == DS_CONSOLE

        for _ in range(FRAMES):
            emulator.run()
            assert not camera.started

        assert any("Must launch in DSi mode" in line for line in read_demo_console(emulator))


@pytest.mark.periph_camera
@pytest.mark.parametrize(
    "color",
    [
        pytest.param(RED, id="red"),
        pytest.param(GREEN, id="green"),
        pytest.param(BLUE, id="blue"),
    ],
)
def test_shows_solid_color(session: SessionFactory, periph_camera: Path, color: Color) -> None:
    with session(periph_camera, camera=solid_camera(color), options=DSI) as emulator:
        for _ in range(FRAMES):
            emulator.run()

        assert_preview(emulator, *repeat(color, 4))


@pytest.mark.periph_camera
def test_preserves_image_orientation(session: SessionFactory, periph_camera: Path) -> None:
    width, height = CAMERA_SIZE
    image = Image.new("RGB", CAMERA_SIZE)
    image.paste(RED, (0, 0, width // 2, height // 2))
    image.paste(GREEN, (width // 2, 0, width, height // 2))
    image.paste(BLUE, (0, height // 2, width // 2, height))
    image.paste(WHITE, (width // 2, height // 2, width, height))

    with session(periph_camera, camera=PillowCameraDriver(repeat(image)), options=DSI) as emulator:
        for _ in range(FRAMES):
            emulator.run()

        assert_preview(emulator, RED, GREEN, BLUE, WHITE)


@pytest.mark.periph_camera
def test_retries_failed_camera_start(session: SessionFactory, periph_camera: Path) -> None:
    camera = FlakyCameraDriver(RED, failures=2)

    with session(periph_camera, camera=camera, options=DSI) as emulator:
        while len(camera.attempts) < camera.failures and camera.frame < RETRY_FRAMES:
            camera.frame += 1
            emulator.run()

        assert len(camera.attempts) == camera.failures
        assert not camera.started
        assert_preview(emulator, *repeat(NEUTRAL_GRAY, 4))

        while camera.frame < RETRY_FRAMES:
            camera.frame += 1
            emulator.run()

        assert camera.started
        assert len(camera.attempts) == camera.failures + 1
        assert all(b - a >= MIN_RETRY_GAP for a, b in pairwise(camera.attempts))
        assert_preview(emulator, *repeat(RED, 4))
