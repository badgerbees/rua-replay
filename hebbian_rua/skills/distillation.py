import asyncio
from collections.abc import Awaitable, Callable

from hebbian_rua.memory import EpisodeTrace, MemoryStore

from .package import SkillPackage
from .registry import SkillRegistry


def recovered(trace: EpisodeTrace) -> bool:
    if not trace.success:
        return False
    if trace.refinement_bailout is not None:
        after = (
            0 if trace.recovery_source is not None else trace.refinement_bailout.turn
        )
        return any(
            step.turn is not None
            and step.turn > after
            and any(
                command.phase == "finished" and command.outcome == "completed"
                for command in step.commands
            )
            for step in trace.steps
        )
    grasp_checks = [
        step.grasp_verified for step in trace.steps if step.grasp_verified is not None
    ]
    if False in grasp_checks and grasp_checks[-1]:
        return True
    commands = sorted(
        (
            (step.turn or index, command)
            for index, step in enumerate(trace.steps, start=1)
            for command in step.commands
            if command.phase == "finished" and command.finished_unix_nano is not None
        ),
        key=lambda entry: int(entry[1].finished_unix_nano or "0"),
    )
    failures: dict[str | None, tuple[int, int]] = {}
    for turn, command in commands:
        stamp = int(command.finished_unix_nano or "0")
        failure = failures.get(command.arm)
        if command.outcome == "completed":
            if failure is not None and failure[0] < turn and failure[1] < stamp:
                return True
        elif command.outcome is not None and (failure is None or turn < failure[0]):
            failures[command.arm] = (turn, stamp)
    return False


class DistillationWorker:
    def __init__(
        self,
        memory: MemoryStore,
        skills: SkillRegistry,
        generate: Callable[[EpisodeTrace], Awaitable[SkillPackage]],
    ) -> None:
        self.memory = memory
        self.skills = skills
        self.generate = generate

    async def run(self, episode: str) -> str | None:
        trace = await asyncio.to_thread(self.memory.trace, episode)
        if not recovered(trace):
            return None
        claim = await asyncio.to_thread(self.memory.claim_distillation, episode)
        if claim is None:
            return None
        draft_id = None
        try:
            bailout = trace.refinement_bailout
            parent = bailout.skill_id if bailout is not None else None
            version = 1
            skill_id = f"recovery-{trace.id}"
            if parent is not None:
                baseline = await asyncio.to_thread(self.skills.load, parent)
                version = baseline.manifest.version + 1
                skill_id += f"-v{version}"
            try:
                try:
                    await asyncio.to_thread(self.skills.load, skill_id)
                except FileNotFoundError:
                    await asyncio.to_thread(self.skills.load, skill_id, verified=False)
            except FileNotFoundError:
                package = await self.generate(trace)
                manifest = package.manifest.model_copy(
                    update={"id": skill_id, "version": version, "refines": parent}
                )
                await asyncio.to_thread(
                    self.skills.save_draft,
                    SkillPackage(manifest=manifest, procedure=package.procedure),
                )
            draft_id = skill_id
            return skill_id
        finally:
            await asyncio.to_thread(
                self.memory.release_distillation, episode, claim, draft_id
            )
