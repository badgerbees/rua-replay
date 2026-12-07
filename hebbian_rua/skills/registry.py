from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from pydantic import JsonValue, TypeAdapter

from .package import (
    CompiledSkill,
    EmbodimentOverride,
    SkillId,
    SkillManifest,
    SkillPackage,
)

_SKILL_ID = TypeAdapter(SkillId)


@dataclass(frozen=True)
class ReplayCase:
    id: str
    observation: dict[str, JsonValue]


@dataclass(frozen=True)
class ReplayResult:
    achieved: dict[str, JsonValue]
    success: bool
    obstacle_contacts: int


class ReplayRejected(ValueError):
    pass


class SkillRegistry:
    def __init__(self, directory: Path = Path(".rua/skills")) -> None:
        self.directory = directory.resolve()

    def _path(self, skill_id: str, *, verified: bool) -> Path:
        directory = self.directory / ("verified" if verified else "drafts")
        package = directory / _SKILL_ID.validate_python(skill_id)
        if directory.is_symlink() or package.is_symlink():
            raise ValueError("Skill directories must not be symbolic links")
        return package

    def _manifest(self, path: Path) -> SkillManifest:
        document = path / "skill.yaml"
        if document.is_symlink():
            raise ValueError("Skill files must not be symbolic links")
        manifest = SkillManifest.model_validate(
            yaml.safe_load(document.read_text(encoding="utf-8"))
        )
        if manifest.id != path.name:
            raise ValueError(
                f"Skill identifier does not match the directory {path.name!r}"
            )
        return manifest

    def catalog(self) -> dict[str, str]:
        root = self.directory / "verified"
        if not root.exists():
            return {}
        return {
            item.name: self._manifest(self._path(item.name, verified=True)).description
            for item in sorted(root.iterdir())
            if item.is_dir() and not item.name.startswith(".")
        }

    def load(
        self,
        skill_id: str,
        *,
        verified: bool = True,
        embodiment: str | None = None,
    ) -> SkillPackage:
        path = self._path(skill_id, verified=verified)
        document = path / "procedure.md"
        if document.is_symlink():
            raise ValueError("Skill files must not be symbolic links")
        manifest = self._manifest(path)
        package = SkillPackage(
            manifest=manifest, procedure=document.read_text(encoding="utf-8")
        )
        if embodiment is not None:
            ref = self._embodiment(path, embodiment)
            if ref.is_file():
                return EmbodimentOverride.model_validate(
                    yaml.safe_load(ref.read_text(encoding="utf-8"))
                ).apply(package)
        return package

    @staticmethod
    def _embodiment(package: Path, name: str) -> Path:
        directory = package / "embodiments"
        ref = directory / f"{_SKILL_ID.validate_python(name)}.yaml"
        if directory.is_symlink() or ref.is_symlink():
            raise ValueError("Embodiment files and folders must not be symbolic links")
        return ref

    async def verify_embodiment(
        self,
        skill_id: str,
        name: str,
        override: EmbodimentOverride,
        replay: Callable[[SkillPackage], Awaitable[bool]],
    ) -> Path:
        base = self.load(skill_id)
        target = self._embodiment(self._path(skill_id, verified=True), name)
        if target.exists():
            raise FileExistsError(target)
        candidate = override.apply(base)
        if candidate == base:
            raise ReplayRejected("An embodiment patch must change the canonical skill")
        if not await replay(candidate):
            raise ReplayRejected(f"Embodiment {name!r} failed cross-morphology replay")
        if self.load(skill_id) != base:
            raise ValueError("Canonical skill changed during replay")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".embodiment-", dir=target.parent) as temporary:
            file = Path(temporary) / target.name
            file.write_text(
                yaml.safe_dump(override.model_dump(mode="json"), sort_keys=False),
                encoding="utf-8",
            )
            # INVARIANT: Publish a complete file and refuse concurrent replacement.
            target.hardlink_to(file)
        return target

    def save_draft(self, package: SkillPackage) -> Path:
        destination = self._path(package.manifest.id, verified=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".skill-", dir=destination.parent) as temporary:
            files = Path(temporary)
            (files / "skill.yaml").write_text(
                yaml.safe_dump(
                    package.manifest.model_dump(mode="json"), sort_keys=False
                ),
                encoding="utf-8",
            )
            (files / "procedure.md").write_text(
                package.procedure + "\n", encoding="utf-8"
            )
            files.rename(destination)
        return destination

    async def verify(
        self,
        skill_id: str,
        cases: Iterable[ReplayCase],
        replay: Callable[[ReplayCase, CompiledSkill], Awaitable[ReplayResult]],
    ) -> Path:
        package = self.load(skill_id, verified=False)
        if package.manifest.program is not None:
            raise ReplayRejected("Executable skills require verify_program")
        seen: set[str] = set()
        for case in cases:
            if not case.id or case.id in seen:
                raise ValueError("Replay cases must have distinct nonempty identifiers")
            seen.add(case.id)
            try:
                skill = package.compile(case.observation)
            except ValueError as error:
                raise ReplayRejected(
                    f"Skill {skill_id!r} failed replay case {case.id!r}: {error}"
                ) from error
            result = await replay(case, skill)
            if (
                not result.success
                or result.obstacle_contacts != 0
                or not skill.satisfied(result.achieved)
            ):
                raise ReplayRejected(
                    f"Skill {skill_id!r} failed replay case {case.id!r}"
                )
        if not seen:
            raise ValueError("Skill verification requires a replay case")
        return self._promote(skill_id, package)

    async def verify_program(
        self,
        skill_id: str,
        case_ids: tuple[str, ...],
        replay: Callable[[str, SkillPackage], Awaitable[ReplayResult]],
    ) -> Path:
        if not case_ids or "" in case_ids or len(set(case_ids)) != len(case_ids):
            raise ValueError(
                "Program verification requires distinct nonempty replay cases"
            )
        package = self.load(skill_id, verified=False)
        if package.manifest.program is None:
            raise ReplayRejected("Draft has no executable program")
        for case_id in case_ids:
            result = await replay(case_id, package)
            if (
                not result.success
                or result.obstacle_contacts != 0
                or not all(
                    item.matches(result.achieved)
                    for item in package.manifest.postconditions
                )
            ):
                raise ReplayRejected(
                    f"Skill {skill_id!r} failed camera replay case {case_id!r}"
                )
        source = self._path(skill_id, verified=False)
        if {file.name for file in source.iterdir()} != {"skill.yaml", "procedure.md"}:
            raise ReplayRejected(
                "Program promotion requires exactly the replayed draft files"
            )
        return self._promote(skill_id, package)

    def _promote(self, skill_id: str, package: SkillPackage) -> Path:
        source = self._path(skill_id, verified=False)
        if self.load(skill_id, verified=False) != package:
            raise ValueError(f"Skill {skill_id!r} changed while replay was running")
        destination = self._path(skill_id, verified=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        return source.rename(destination)
