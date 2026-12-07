import asyncio
import json
import re
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import cyclopts
from pick_place import PickPlaceLayout, TwinSnapshot
from pick_place_oracle import run_oracle
from pydantic import BaseModel, ConfigDict, JsonValue

from hebbian_rua.client.station_client import StationClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PICK_PLACE_PROFILE = HERE / "profiles/pick-place.toml"
HTTP_ADDRESS = re.compile(r"^HTTP on (http://127\.0\.0\.1:\d+)$", re.MULTILINE)
command_line = cyclopts.App(help="Run the zero-API-cost MuJoCo pick-and-place oracle.")


class Score(BaseModel):
    model_config = ConfigDict(extra="forbid")
    placed: bool
    obstacle_contacts: int
    success: bool
    observations: dict[str, JsonValue]
    snapshot: TwinSnapshot | None = None


@asynccontextmanager
async def launch(
    arguments: list[str], log: Path
) -> AsyncGenerator[asyncio.subprocess.Process]:
    with log.open("wb") as output:
        process = await asyncio.create_subprocess_exec(
            *arguments,
            cwd=ROOT,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=output,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            yield process
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=10)
                except TimeoutError:
                    process.kill()
                    await process.wait()


async def score_episode(
    binary: Path,
    seed: int,
    run: Callable[
        [StationClient, PickPlaceLayout, Callable[[], Score]], Awaitable[None]
    ],
    *,
    initial_state: Path | None = None,
    capture_state: bool = False,
    profile: Path = PICK_PLACE_PROFILE,
    trajectory: Path | None = None,
    work_directory: Path | None = None,
) -> Score:
    with (
        TemporaryDirectory(prefix="rua-pick-")
        if work_directory is None
        else nullcontext(work_directory)
    ) as temporary:
        directory = Path(temporary)
        station_log = directory / "station.log"
        simulator_log = directory / "simulator.log"
        score_file = directory / "score.json"
        sockets = directory / "station"

        def read_score() -> Score:
            return Score.model_validate_json(score_file.read_bytes())

        async with launch(
            [
                str(binary.resolve()),
                "serve",
                "--local-only-no-remote-cameras",
                "--http-address",
                "127.0.0.1:0",
                "--media-address",
                "127.0.0.1:0",
                "--profile",
                str(profile.resolve()),
                "--work-directory",
                str(sockets),
                "--simulator-connect-seconds",
                "120",
            ],
            station_log,
        ) as station_process:
            try:
                async with asyncio.timeout(120):
                    while True:
                        if station_process.returncode is not None:
                            raise RuntimeError("The station exited during startup")
                        address = HTTP_ADDRESS.search(
                            station_log.read_text(encoding="utf-8", errors="replace")
                        )
                        if (
                            address is not None
                            and (sockets / "arm.plant.sock").exists()
                        ):
                            break
                        await asyncio.sleep(0.05)
                async with (
                    launch(
                        [
                            sys.executable,
                            str(HERE / "run.py"),
                            "--socket-directory",
                            str(sockets),
                            "--pick-place-seed",
                            str(seed),
                            "--score-file",
                            str(score_file),
                            *(
                                ["--initial-state", str(initial_state.resolve())]
                                if initial_state is not None
                                else []
                            ),
                            *(["--capture-state"] if capture_state else []),
                            *(
                                ["--trajectory", str(trajectory.resolve())]
                                if trajectory is not None
                                else []
                            ),
                        ],
                        simulator_log,
                    ) as simulator_process,
                    asyncio.timeout(300),
                ):
                    while not score_file.is_file():
                        if simulator_process.returncode is not None:
                            raise RuntimeError("MuJoCo exited during startup")
                        await asyncio.sleep(0.05)
                    async with StationClient(address[1]) as station:
                        async with asyncio.timeout(10):
                            while not all(
                                arm.measured_joints
                                for arm in (await station.state()).arms
                            ):
                                await asyncio.sleep(0.05)
                        await run(station, PickPlaceLayout.seeded(seed), read_score)
                        # WHY: Allow the physics scorer's dwell to elapse after release.
                        await asyncio.sleep(0.5)
                    if (
                        station_process.returncode is not None
                        or simulator_process.returncode is not None
                    ):
                        raise RuntimeError(
                            "A benchmark process exited during the episode"
                        )
                    return read_score()
            except Exception as error:
                station_diagnostics = station_log.read_text(
                    encoding="utf-8", errors="replace"
                )
                simulation_diagnostics = (
                    simulator_log.read_text(encoding="utf-8", errors="replace")
                    if simulator_log.exists()
                    else ""
                )
                error.add_note(
                    f"Station log:\n{station_diagnostics}\nSimulator log:\n{simulation_diagnostics}"
                )
                raise


@command_line.default
async def oracle(
    *,
    station_binary: Path,
    seeds: Annotated[tuple[int, ...], cyclopts.Parameter(name="--seed")] = (0,),
    profile: Path = PICK_PLACE_PROFILE,
    parallel_jaw: bool = False,
) -> int:
    if not station_binary.is_file():
        raise ValueError("The station binary must exist")
    passed = True

    async def run(
        station: StationClient,
        layout: PickPlaceLayout,
        _read_score: Callable[[], Score],
    ) -> None:
        await run_oracle(station, layout, parallel_jaw=parallel_jaw)

    for seed in seeds:
        score = await score_episode(station_binary, seed, run, profile=profile)
        print(
            json.dumps(
                {
                    "seed": seed,
                    **score.model_dump(exclude={"observations", "snapshot"}),
                    "api_cost_usd": 0,
                }
            )
        )
        passed &= score.success
    return 0 if passed else 1


if __name__ == "__main__":
    command_line()
