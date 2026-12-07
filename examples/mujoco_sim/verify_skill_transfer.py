import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import cyclopts
import yaml
from benchmark import PICK_PLACE_PROFILE, Score, score_episode
from evaluate_morphology import SKILL_ID, placement_tools
from evaluate_procedural import grasp_verifier
from pick_place import PickPlaceLayout
from replay_so101_skill import drive

from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.llm.robot_tools import RobotTools
from hebbian_rua.client.llm.types import RobotToolCall
from hebbian_rua.client.station_client import StationClient
from hebbian_rua.memory import MemoryStore
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import SkillRegistry
from hebbian_rua.skills.package import EmbodimentOverride

command_line = cyclopts.App(help="Verify the bundled skill on SO-101 and UR5e offline.")


async def verify(
    station_binary: Path,
    profile: Path,
    embodiment: str,
    seed: int,
    scratch: Path,
    trajectory: Path | None,
) -> Score:
    registry = SkillRegistry(Path(__file__).with_name("skills"))
    package = registry.load(SKILL_ID, embodiment=embodiment)
    store = MemoryStore(scratch / f"{embodiment}.sqlite3")
    session: EpisodeRobotTools | None = None

    async def run(
        station: StationClient,
        _layout: PickPlaceLayout,
        read: Callable[[], Score],
    ) -> None:
        nonlocal session
        arm = station.arm(await station.resolve_arm_name())
        async with station.holding_lease("Offline skill verification") as lease:
            if (await arm.state()).mode != ArmMode.holding and not (
                await arm.enable()
            ).completed:
                raise RuntimeError("The simulated arm did not enable")
            session = EpisodeRobotTools(
                RobotTools(station, lease, arm.name),
                store,
                task=SKILL_ID,
                workspace=embodiment,
                skills=registry,
                embodiment=embodiment,
                interpret_observation=lambda _: read().observations,
                verify_grasp=grasp_verifier(read),
                obstacle_contacts=lambda: read().obstacle_contacts,
            )
            if embodiment == "so101":
                await drive(session, read, package)
                return

            ref = registry.directory / "verified" / SKILL_ID / "embodiments/ur5e.yaml"
            patch = EmbodimentOverride.model_validate(
                yaml.safe_load(ref.read_text(encoding="utf-8"))
            )
            tools = placement_tools(registry, patch)(session, read)
            for name, args in (
                ("load_skill", {"id": SKILL_ID}),
                ("execute_skill_placement", {}),
            ):
                current = await tools.observe()
                [result] = await tools.execute(
                    [RobotToolCall(name, name, args)],
                    expected_revisions=current.revisions,
                )
                if result.is_error or result.halt or result.interrupted:
                    raise RuntimeError(result.text)

    score = await score_episode(
        station_binary, seed, run, profile=profile, trajectory=trajectory
    )
    assert session is not None
    await session.finish(success=score.success)
    return score


@command_line.default
async def main(
    *,
    station_binary: Path,
    ur5e_profile: Path,
    so101_seed: int = 13,
    ur5e_seed: int = 22,
    video_dir: Path | None = None,
) -> int:
    cases = {
        "so101": (PICK_PLACE_PROFILE, so101_seed),
        "ur5e": (ur5e_profile, ur5e_seed),
    }
    with TemporaryDirectory(prefix="rua-replay-verify-") as directory:
        scratch = Path(directory)
        async with asyncio.TaskGroup() as group:
            tasks = {
                name: group.create_task(
                    verify(
                        station_binary,
                        profile,
                        name,
                        seed,
                        scratch,
                        scratch / f"{name}.jsonl" if video_dir is not None else None,
                    )
                )
                for name, (profile, seed) in cases.items()
            }
        passed = True
        for name, task in tasks.items():
            score = task.result()
            print(
                json.dumps(
                    {
                        "arm": name,
                        "seed": cases[name][1],
                        "skill": SKILL_ID,
                        **score.model_dump(exclude={"observations", "snapshot"}),
                        "api_requests": 0,
                    }
                ),
                flush=True,
            )
            passed &= score.success
            if video_dir is not None and score.success:
                from render_skill_demo import render

                await asyncio.to_thread(
                    render, scratch / f"{name}.jsonl", video_dir, name, cases[name][1]
                )
    return 0 if passed else 1


if __name__ == "__main__":
    command_line()
