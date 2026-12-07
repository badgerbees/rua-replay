import asyncio
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
from openai import AsyncOpenAI
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseInputItemParam,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextConfigParam,
    ToolParam,
)

from hebbian_rua.client.contract.station_api import RecordingStatus
from hebbian_rua.client.llm.hybrid import HybridEscalationRunner
from hebbian_rua.client.llm.openai import OpenAIRobotTools
from hebbian_rua.client.llm.robot_tools import CallWrapper, CapturedObservation
from hebbian_rua.client.llm.tool_turn import ModelObservation
from hebbian_rua.client.llm.types import (
    RobotObservation,
    RobotToolCall,
    RobotToolResult,
    RobotToolSpec,
)
from hebbian_rua.client.station_client import StationClient
from hebbian_rua.memory import (
    AdvisoryFact,
    CommandEvidence,
    EpisodeTrace,
    MemoryStore,
    TraceStep,
)
from hebbian_rua.memory.failures import failure_tags
from hebbian_rua.memory.models import SkillBailout
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import (
    CompiledSkill,
    Condition,
    Parameter,
    ReplayCase,
    ReplayResult,
    SkillManifest,
    SkillPackage,
    SkillRegistry,
)
from hebbian_rua.skills.distillation import DistillationWorker, recovered
from hebbian_rua.skills.openai import distiller
from hebbian_rua.skills.package import EmbodimentOverride, PlacementProgram


def test_distiller_corrects_trace_paths_in_observation_keys() -> None:
    async def run() -> None:
        keys = iter(("scene_observation.placed", "placed"))
        prompts: list[list[ResponseInputItemParam]] = []

        async def request(
            *,
            model: str,
            input: list[ResponseInputItemParam],
            text: ResponseTextConfigParam,
            max_output_tokens: int,
            store: bool,
        ) -> Response:
            prompts.append(input)
            result = json.dumps(
                {
                    "manifest": {
                        "id": "recovery",
                        "description": "Resume placement",
                        "preconditions": [{"observation": next(keys), "equals": False}],
                        "parameters": {},
                        "postconditions": [{"observation": "placed", "equals": True}],
                    },
                    "procedure": "Observe the arm after stopping, then resume placement.",
                }
            )
            return Response.model_construct(
                status="completed",
                output=[
                    ResponseOutputMessage(
                        id="message",
                        role="assistant",
                        status="completed",
                        type="message",
                        content=[
                            ResponseOutputText(
                                type="output_text", text=result, annotations=[]
                            )
                        ],
                    )
                ],
            )

        trace = EpisodeTrace(
            id="episode",
            task="pick",
            workspace="sim",
            success=True,
            steps=[
                TraceStep(
                    call_id="1",
                    tool="move",
                    requested={},
                    expected_revisions={},
                    scene_observation={"placed": False},
                    result={},
                    is_error=False,
                    halted=False,
                    interrupted=False,
                    commands=[],
                )
            ],
        )
        async with AsyncOpenAI(api_key="local-test-key") as client:
            package = await distiller(client, request=request)(trace)
        assert package.manifest.preconditions[0].observation == "placed"
        assert len(prompts) == 2
        assert "Unknown observation keys: scene_observation.placed" in str(
            prompts[1][-1]
        )

    asyncio.run(run())


def test_priors_yield_to_live_observations_revision_and_expiry(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    fact = AdvisoryFact(
        workspace="sim-a",
        key="grasp_offset",
        value=[0.0, 0.0, 0.02],
        source="camera and grasp measurements",
        observed_unix_ns=100,
        expires_unix_ns=200,
        revisions={"arm": 4},
    )
    store.save_fact(fact)
    store.save_fact(fact.model_copy(update={"observed_unix_ns": 99, "value": None}))
    reopened = MemoryStore(store.path)
    assert reopened.advisory_priors(
        workspace="sim-a", revisions={"arm": 4}, live={}, now_ns=150
    ) == {"grasp_offset": fact}
    assert (
        reopened.advisory_priors(
            workspace="sim-a",
            revisions={"arm": 4},
            live={"grasp_offset": None},
            now_ns=150,
        )
        == {}
    )
    assert (
        reopened.advisory_priors(
            workspace="sim-a", revisions={"arm": 5}, live={}, now_ns=150
        )
        == {}
    )
    assert (
        reopened.advisory_priors(
            workspace="sim-a", revisions={"arm": 4}, live={}, now_ns=200
        )
        == {}
    )


class _RecordingStation:
    async def recording_status(self) -> RecordingStatus:
        return RecordingStatus.model_validate({"state": "recording", "name": "session"})


class _Robot:
    arm = "arm"
    station = cast(StationClient, _RecordingStation())

    def __init__(
        self, noncompleted: tuple[str, ...] = ("1",), collisions: tuple[str, ...] = ()
    ) -> None:
        self.noncompleted = noncompleted
        self.collisions = collisions

    @property
    def tools(self) -> list[RobotToolSpec]:
        return []

    async def observe(self, note: str = "") -> RobotObservation:
        return (await self.capture(note)).observation

    async def capture(
        self,
        note: str = "",
        extra_lines: Sequence[str] = (),
        *,
        wait_milliseconds: int | None = None,
    ) -> CapturedObservation:
        return CapturedObservation(
            RobotObservation("\n".join(extra_lines), {}, data={}, revisions={"arm": 4})
        )

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        assert expected_revisions == {"arm": 4}
        path = Path(__file__).parent / "fixtures/model-command-outcomes.json"
        results = []
        for call in calls:
            raw = json.loads(path.read_text())[0]["record"]
            raw["command_id"] = call.call_id
            raw["phase"]["completion"].update(
                outcome="stopped_short"
                if call.call_id in self.noncompleted
                else "completed",
                finished_unix_nano=f"{call.call_id}000000000",
            )
            if call.call_id in self.collisions:
                raw["phase"]["completion"]["detail"] = "collision with obstacle"
            raw["phase"]["achieved"] = {
                "joints": [0.1],
                "position": [0.21, 0.0, 0.1],
                "sampled_at": 1.0,
            }
            results.append(
                RobotToolResult(
                    call, "formatted", call.call_id in self.noncompleted, data=raw
                )
            )
        return results


def test_recovered_motion_is_indexed_and_distilled_once(tmp_path: Path) -> None:
    async def exercise() -> None:
        store = MemoryStore(tmp_path / "memory.sqlite3")
        registry = SkillRegistry(tmp_path / "skills")
        invoked: list[str] = []

        async def generate(trace: EpisodeTrace) -> SkillPackage:
            invoked.append(trace.id)
            first, last = trace.steps
            assert first.commands[0].achieved == {
                "joints": [0.1],
                "position": [0.21, 0.0, 0.1],
                "sampled_at": 1.0,
            }
            assert last.commands[0].outcome == "completed"
            return SkillPackage(
                manifest=SkillManifest(
                    id="pick",
                    description="Pick the visible block",
                    preconditions=[Condition(observation="visible", equals=True)],
                    parameters={
                        "approach": Parameter(
                            observation="block", offset_metres=(0, 0, 0.04)
                        )
                    },
                    postconditions=[Condition(observation="placed", equals=True)],
                ),
                procedure="Use approach to align with the current block.",
            )

        worker = DistillationWorker(store, registry, generate)
        session = EpisodeRobotTools(
            _Robot(),
            store,
            task="pick",
            workspace="sim",
            skills=registry,
            distill=worker.run,
        )
        for call_id in ("1", "2"):
            [result] = await session.execute(
                [RobotToolCall(call_id, "move", {"target": [0.2, 0, 0.1]})],
                expected_revisions={"arm": 4},
            )
            assert result.text == "formatted"
        draft = await session.finish(success=True)
        assert draft is not None
        assert await worker.run(session.episode) is None
        assert invoked == [session.episode]
        [failure] = store.failures(
            workspace="sim", task="pick", outcome="stopped_short"
        )
        assert failure.episode_id == session.episode
        assert failure.step.call_id == "1"
        assert failure.step.mcap_path == "session/recording.mcap"
        assert failure.step.expected_revisions == {"arm": 4}
        assert registry.catalog() == {}

        async def failed_replay(
            _case: ReplayCase, _skill: CompiledSkill
        ) -> ReplayResult:
            return ReplayResult({"placed": True}, True, 1)

        case = ReplayCase(
            "shifted block", {"visible": True, "block": [0.24, 0.04, 0.01]}
        )
        with pytest.raises(ValueError, match="failed replay"):
            await registry.verify(draft, [case], failed_replay)

        async def successful_replay(
            replay_case: ReplayCase, skill: CompiledSkill
        ) -> ReplayResult:
            assert replay_case.id == case.id
            assert skill.parameters["approach"] == [0.24, 0.04, 0.05]
            return ReplayResult({"placed": True}, True, 0)

        await registry.verify(draft, [case], successful_replay)
        assert registry.catalog() == {draft: "Pick the visible block"}

    asyncio.run(exercise())


def test_camera_grasp_recovery_creates_a_draft_that_requires_program_replay(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        registry = SkillRegistry(tmp_path / "skills")
        store = MemoryStore(tmp_path / "memory.sqlite3")
        package = SkillPackage(
            manifest=SkillManifest(
                id="pick",
                description="Place the block",
                preconditions=[],
                parameters={
                    "approach": Parameter(observation="block"),
                    "tray": Parameter(observation="tray"),
                },
                postconditions=[Condition(observation="placed", equals=True)],
                program=PlacementProgram(
                    pickup_approach="approach",
                    lift_clearance="approach",
                    transfer=("tray",),
                    release="tray",
                    retreat="tray",
                ),
            ),
            procedure="Verify the grasp before transfer.",
        )

        async def generate(trace: EpisodeTrace) -> SkillPackage:
            assert [step.grasp_verified for step in trace.steps] == [False, True]
            return package

        worker = DistillationWorker(store, registry, generate)
        session = EpisodeRobotTools(
            _Robot(()),
            store,
            task="pick",
            workspace="camera",
            distill=worker.run,
        )
        await session.observe()
        await session.record_grasp_check(False)
        await session.record_grasp_check(True)
        draft = await session.finish(success=True)
        assert draft is not None

        async def advisory(_case: ReplayCase, _skill: CompiledSkill) -> ReplayResult:
            pytest.fail("An executable draft reached the advisory replay callback")

        with pytest.raises(ValueError, match="verify_program"):
            await registry.verify(draft, [ReplayCase("scene", {})], advisory)

        async def replay(case: str, candidate: SkillPackage) -> ReplayResult:
            assert candidate.manifest.program == package.manifest.program
            return ReplayResult({"placed": True}, True, int(case == "contact"))

        with pytest.raises(ValueError, match="failed camera replay"):
            await registry.verify_program(draft, ("clear", "contact"), replay)
        assert draft not in registry.catalog()
        await registry.verify_program(draft, ("clear",), replay)
        assert registry.load(draft).manifest.program == package.manifest.program

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("reason", "evidence"),
    [
        ("grasp_verification", "grasp"),
        ("station_outcome", "station"),
        ("obstacle_contact", "diagnostics"),
        ("obstacle_contact", "measured"),
        ("obstacle_contact", "mixed"),
    ],
)
def test_skill_bailout_ends_skill_use_and_refines_after_recovery(
    tmp_path: Path, reason: str, evidence: str
) -> None:
    async def exercise() -> None:
        store = MemoryStore(tmp_path / "memory.sqlite3")
        registry = SkillRegistry(tmp_path / "skills")
        original = SkillPackage(
            manifest=SkillManifest(
                id="pick",
                description="Pick the block",
                preconditions=[],
                parameters={},
                postconditions=[Condition(observation="placed", equals=True)],
            ),
            procedure="Read the block position.",
        )

        async def replay(_case: ReplayCase, _skill: CompiledSkill) -> ReplayResult:
            return ReplayResult({"placed": True}, True, 0)

        cases = [ReplayCase("sim", {"placed": False})]
        registry.save_draft(original)
        await registry.verify("pick", cases, replay)

        async def generate(trace: EpisodeTrace) -> SkillPackage:
            [event] = trace.bailouts
            assert event.event == "skill_bailout"
            assert event.skill_id == "pick"
            assert event.reason == reason
            assert trace.steps[-1].turn == event.turn + 2
            return original.model_copy(
                update={"procedure": "Verify lift before transfer."}
            )

        worker = DistillationWorker(store, registry, generate)
        contacts = 5
        session = EpisodeRobotTools(
            _Robot(
                ("1", "3", "4") if evidence == "station" else (),
                collisions=(
                    {"diagnostics": ("1", "3", "4"), "mixed": ("1", "3")}.get(
                        evidence, ()
                    )
                ),
            ),
            store,
            task="pick",
            workspace="sim",
            skills=registry,
            distill=worker.run,
            verify_grasp=(
                (lambda commands: commands[-1].command_id == "2")
                if evidence == "grasp"
                else None
            ),
            obstacle_contacts=lambda: contacts,
        )

        async def execute(call_id: str, tool: str) -> RobotToolResult:
            nonlocal contacts
            if (evidence == "measured" and call_id in {"1", "3", "4"}) or (
                evidence == "mixed" and call_id in {"1", "4"}
            ):
                contacts += 1
            [result] = await session.execute(
                [
                    RobotToolCall(
                        call_id, tool, {"id": "pick"} if tool == "load_skill" else {}
                    )
                ],
                expected_revisions={"arm": 4},
            )
            return result

        loaded = await execute("load", "load_skill")
        assert not loaded.is_error
        assert "two consecutive failed grasp checks" in loaded.text
        for call_id in ("1", "2", "3"):
            await execute(call_id, "move")
            assert session.bailout is None
        assert "Skill bailout" in (await execute("4", "move")).text
        assert "fresh observation" in (await session.observe()).text
        assert (await execute("reload", "load_skill")).is_error
        await execute("5", "move")
        draft = await session.finish(success=True)
        if reason == "obstacle_contact":
            trace = store.trace(session.episode)
            assert [
                step.call_id for step in trace.steps if "collision" in step.failure_tags
            ] == ["1", "3", "4"]
        assert draft is not None
        refined = registry.load(draft, verified=False)
        assert refined.manifest.refines == "pick"
        assert refined.manifest.version == 2
        assert draft not in registry.catalog()
        await registry.verify(draft, cases, replay)
        assert draft in registry.catalog()

    asyncio.run(exercise())


def test_hybrid_reuses_tool_history_and_fresh_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async def observe(
            adapter: OpenAIRobotTools, *, wait_for_recovery: bool = False
        ) -> ModelObservation[ResponseInputItemParam]:
            observed = await adapter.robot.observe()
            return ModelObservation(
                {"role": "user", "content": "Current pose " + observed.text},
                observed.revisions,
            )

        monkeypatch.setattr(OpenAIRobotTools, "observe", observe)
        registry = SkillRegistry(tmp_path / "skills")
        registry.save_draft(
            SkillPackage(
                manifest=SkillManifest(
                    id="pick",
                    description="Pick",
                    preconditions=[],
                    parameters={},
                    postconditions=[Condition(observation="placed", equals=True)],
                ),
                procedure="Check the grasp.",
            )
        )

        async def replay(_case: ReplayCase, _skill: CompiledSkill) -> ReplayResult:
            return ReplayResult({"placed": True}, True, 0)

        await registry.verify("pick", [ReplayCase("replay", {})], replay)
        session = EpisodeRobotTools(
            _Robot(()),
            MemoryStore(tmp_path / "memory.sqlite3"),
            task="pick",
            workspace="sim",
            skills=registry,
            verify_grasp=lambda _commands: False,
        )
        seen: list[list[ResponseInputItemParam]] = []
        turn_specs = iter(
            (("load_skill", '{"id":"pick"}'), ("move", "{}"), ("move", "{}"))
        )

        async def request(
            *,
            model: str,
            input: list[ResponseInputItemParam],
            tools: list[ToolParam],
            max_output_tokens: int,
            store: bool,
        ) -> Response:
            seen.append(input)
            if model == "gpt-6.2-sol":
                return Response.model_construct(status="completed", output=[])
            tool, arguments = next(turn_specs)
            return Response.model_construct(
                status="completed",
                output=[
                    ResponseFunctionToolCall(
                        type="function_call",
                        call_id=str(len(seen)),
                        name=tool,
                        arguments=arguments,
                    )
                ],
            )

        receipts = await HybridEscalationRunner(request).run(
            session, [], context=lambda: "Block visible", max_turns=4
        )
        assert [receipt.model for receipt in receipts] == ["gpt-6-luna"] * 3 + [
            "gpt-6.2-sol"
        ]
        baton = json.dumps(seen[-1])
        assert "skill was abandoned" in baton
        assert "Current pose Skill aborted" in baton
        assert baton.count('"type": "function_call_output"') == 3

    asyncio.run(run())


def test_twin_recovery_keeps_failure_and_recovery_evidence_separate(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    failed = store.start("pick", "sim")
    with pytest.raises(ValueError, match="finished original episode"):
        store.start("pick", "sim", recovery_source=failed)
    store.append(
        failed,
        [],
        bailout=SkillBailout(skill_id="pick", turn=2, reason="grasp_verification"),
    )
    store.finish(failed, success=False)
    child = store.start("pick", "sim", recovery_source=failed)
    store.append(
        child,
        [
            TraceStep(
                call_id="model",
                tool="move",
                turn=1,
                requested={},
                expected_revisions={"arm": 1},
                result=None,
                is_error=False,
                halted=False,
                interrupted=False,
                commands=[
                    CommandEvidence(
                        command_id="twin-command",
                        arm="arm",
                        phase="finished",
                        outcome="completed",
                        finished_unix_nano="10000000",
                    )
                ],
            )
        ],
    )
    assert not recovered(store.trace(child))
    store.finish(child, success=True)
    trace = store.trace(child)
    assert trace.recovery_source is not None
    assert trace.recovery_source.id == failed
    assert trace.refinement_bailout is not None
    assert trace.refinement_bailout.skill_id == "pick"
    assert not trace.bailouts
    assert trace.steps[0].commands[0].command_id == "twin-command"
    assert recovered(trace)


def test_embodiment_is_loaded_only_after_passing_replay(tmp_path: Path) -> None:
    async def exercise() -> None:
        registry = SkillRegistry(tmp_path / "skills")
        manifest = SkillManifest(
            id="pick_and_place_obstacle",
            description="Pick up the block",
            preconditions=[],
            parameters={
                "approach": Parameter(observation="block", offset_metres=(0, 0, 0.04))
            },
            postconditions=[Condition(observation="placed", equals=True)],
            version=2,
        )
        base = SkillPackage(manifest=manifest, procedure="Use the current block pose.")
        registry.save_draft(base)

        async def promote(_case: ReplayCase, _skill: CompiledSkill) -> ReplayResult:
            return ReplayResult({"placed": True}, True, 0)

        await registry.verify(
            manifest.id, [ReplayCase("so101", {"block": [0.2, 0, 0.01]})], promote
        )
        patch = EmbodimentOverride(
            guidance="Use the parallel gripper's centered grasp.",
            parameters={
                "approach": Parameter(observation="block", offset_metres=(0, 0, 0.07))
            },
            clearance_checks={"approach": 90},
        )

        async def fail(_candidate: SkillPackage) -> bool:
            return False

        with pytest.raises(ValueError, match="failed cross-morphology replay"):
            await registry.verify_embodiment(manifest.id, "ur5e", patch, fail)
        assert registry.load(manifest.id, embodiment="ur5e") == base

        async def passed(candidate: SkillPackage) -> bool:
            assert candidate.compile({"block": [0.2, 0, 0.01]}).parameters[
                "approach"
            ] == [0.2, 0, 0.08]
            return True

        reference = await registry.verify_embodiment(manifest.id, "ur5e", patch, passed)
        assert reference.name == "ur5e.yaml"
        assert registry.load(manifest.id, embodiment="so101") == base
        assert registry.load(manifest.id, embodiment="ur5e").manifest.version == 3

    asyncio.run(exercise())


def test_failure_taxonomy_uses_station_evidence() -> None:
    assert failure_tags(
        {"command": {"path_limited": {"reason": "table surface guard"}}}
    ) == ["collision"]
    assert failure_tags({"reason": "singular Jacobian and wrist limit"}) == [
        "wrist_orientation",
        "singularity",
    ]
    assert failure_tags({"phase": {"detail": "Feedback tracking error"}}) == []
