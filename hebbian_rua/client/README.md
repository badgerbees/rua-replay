# RUA Python SDK

Use the RUA Python SDK to read robot state and camera observations, send
commands and execute action sequences on a running station. Install it with
`uv add hebbian-rua`.
Import `RobotTools` and `StationClient` from `hebbian_rua`; use
`OpenAIRobotTools`, `AnthropicRobotTools` or `GeminiRobotTools` from the matching
`hebbian_rua.client.llm.openai`, `.anthropic` or `.gemini` module with your model SDK.
Start with the [read-only state check](../../examples/python/README.md#read-your-arms-state)
or run one of the [agent examples](../../examples/python/README.md#run-an-agent).
`StationClient()` uses `HEBBIAN_STATION_URL` or `http://127.0.0.1:8792` for
station requests, including observations. Set `media_server` or
`HEBBIAN_MEDIA_SERVER` to use the media companion directly for individual camera
requests. The SDK fetches
[sequence image history](../../docs/model-output.md#images-during-action-sequences)
from the station by execution ID. The examples use the default model view.
Use the [motion unit converters](../../docs/write-your-own-loop.md#choose-motion-units-in-the-sdk)
to prepare direct SDK requests in your preferred units.

The Python package contains a PyO3 extension for CPython 3.12 and later.
Published wheels include the Rust client. Source installs build it with maturin.
A lease context awaits release on exit. The lease object exposes its status and
operations. Use `Lease.send` and `Lease.cancel_operation` when you need a
caller-assigned operation ID. Use `StationClient.wait_for_command` with a
returned command ID to observe its outcome. Use `execution = await lease.start_sequence_execution(source)`
to obtain a handle bound to the accepting station. Use `await execution.wait()` for
completion or `await execution.cancel()` to stop the sequence. A station restart
invalidates the handle and its follow-up requests return HTTP 409.
HTTP failures surface as `hebbian_rua.HttpError` with the status and response
body in `status` and `body`.

Use [the control model](../../docs/control-model.md) for a custom control
program, or [model output](../../docs/model-output.md) to change presentation
while keeping the existing loop.

Custom integrations can use `RobotToolCall`, `RobotToolResult`, `RobotToolSpec`
and `RobotObservation` from `hebbian_rua` directly. The core SDK does not import
or require a model provider.

## Procedural memory

Wrap an existing `RobotTools` session in
`hebbian_rua.memory.runtime.EpisodeRobotTools` and pass the wrapper to any of
the Python model adapters. Use a `MemoryStore` for the SQLite database and a
`SkillRegistry` for progressive access to replay-verified packages. Supply a
workspace identity that distinguishes the station and its calibration, and an
observation interpreter if your application provides named scene observations.
Live observations take precedence over matching historical priors.

```python
from hebbian_rua.memory import MemoryStore
from hebbian_rua.memory.runtime import EpisodeRobotTools
from hebbian_rua.skills import SkillRegistry

session = EpisodeRobotTools(
    robot_tools,
    MemoryStore(),
    task="Pick up the block",
    workspace=workspace_id,
    skills=SkillRegistry(),
)
```

Pass `session.reusable_context()` to the model once per episode. For the
OpenAI Responses API, use `hebbian_rua.skills.openai.developer_context`
as the first `input` item. To enable automated drafting, construct a
`DistillationWorker` with an async generator that returns a `SkillPackage`
and pass `worker.run` as the session's `distill` callback. The optional
`hebbian_rua.skills.openai.distiller(client)` generator uses GPT-6 Luna.
Call `await session.finish(success=observed_success)` with a task result
determined by your application. The worker uses confirmed command outcomes
from successful recoveries and writes drafts. `SkillRegistry.verify`
compiles a draft against replay observations and promotes it only if the
replay succeeds, meets the postconditions, and reports no obstacle contacts.

A loaded package bails out after two consecutive failed grasp checks,
non-completed station outcomes, or collision strikes. Applications can
provide `verify_grasp` for new grasp verdicts and `obstacle_contacts` for a
cumulative simulator contact count. Bailout disables skill loading for
that episode and records the skill and reason. A confirmed recovery can yield
a new draft linked to the verified parent.

For OpenAI Responses, `hebbian_rua.client.llm.hybrid.HybridEscalationRunner`
starts with GPT-6 Luna and uses GPT-6.2 Sol after a bailout, with one
client-owned message history and the same robot tool session. For a simulator
recovery in a separate session, pass the failed episode ID as
`recovery_source`. Memory keeps the original evidence and the new station
outcomes separate.

The store defaults to `.rua/memory.sqlite3` and the registry to
`.rua/skills`. Each package contains `skill.yaml` and `procedure.md`.
An optional `embodiments/<name>.yaml` reference supplies geometry-specific
guidance and observation bindings when the caller selects that embodiment.
The station still owns motion admission and safety. See the
[MuJoCo fixture](../../examples/mujoco_sim/README.md#pick-and-place-benchmark)
for a simulator-scored example.

Advanced clients can compile action sequences before acquiring control with
`StationClient.compile_action_sequence(source)`, inspect retained artifacts with
`inspect_compilation(id)`, and submit them with `Lease.start_compiled_execution(id)`.
The returned `SequenceExecution` handle binds follow-up requests to the admitting
station instance. Call `await execution.wait()` for the terminal result.
Compilation returns a `ProgramCompiled` or `ProgramRejected` value.
Save the inspection artifact's JSON for export and load it with
`import_compilation(artifact)`, which recompiles its source. An optional
`continuation=ProgramContinuation(...)` selects a prior execution's unattempted
suffix explicitly. See the
[compile-before-running example](../../docs/control-model.md#compile-before-running)
for diagnostics, artifact lifetime and execution semantics.
