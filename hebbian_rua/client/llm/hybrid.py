"""Client-owned Responses history for an episode that can switch actors."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from openai.types.responses import Response, ResponseInputItemParam, ToolParam

from hebbian_rua.client.llm.openai import OpenAIRobotTools
from hebbian_rua.client.llm.robot_tools import ArmRecoveryEnded, RobotToolSession


class ResponsesRequest(Protocol):
    async def __call__(
        self,
        *,
        model: str,
        input: list[ResponseInputItemParam],
        tools: list[ToolParam],
        max_output_tokens: int,
        store: bool,
    ) -> Response: ...


class BailoutSession(RobotToolSession, Protocol):
    @property
    def bailout(self) -> object | None: ...


@dataclass(frozen=True)
class ResponseTurn:
    model: str
    response: Response


class HybridEscalationRunner:
    """Use Luna until the session reports a station or grasp bailout."""

    def __init__(self, request: ResponsesRequest) -> None:
        self.request = request

    async def run(
        self,
        robot: BailoutSession,
        history: list[ResponseInputItemParam],
        *,
        context: Callable[[], str | None],
        max_turns: int,
    ) -> list[ResponseTurn]:
        return await run_responses(
            robot,
            self.request,
            history,
            context=context,
            max_turns=max_turns,
            actor=lambda: "gpt-6.2-sol" if robot.bailout is not None else "gpt-6-luna",
        )


async def run_responses(
    robot: RobotToolSession,
    request: ResponsesRequest,
    history: list[ResponseInputItemParam],
    *,
    context: Callable[[], str | None],
    max_turns: int,
    actor: Callable[[], str],
) -> list[ResponseTurn]:
    adapter = OpenAIRobotTools(robot)
    history = list(history)
    receipts = []
    tools = adapter.tools
    for _ in range(max_turns):
        try:
            observed = await adapter.observe(wait_for_recovery=True)
        except ArmRecoveryEnded:
            break
        scene = context()
        if scene is None:
            break
        current: list[ResponseInputItemParam] = [
            observed.message,
            {"role": "user", "content": scene},
        ]
        model = actor()
        if receipts and receipts[-1].model != model:
            current.insert(
                0,
                {
                    "role": "developer",
                    "content": "The skill was abandoned and the actor has changed. Use the new station observation to recover. Skill loading is disabled for the rest of the episode.",
                },
            )
        response = await request(
            model=model,
            input=[*history, *current],
            tools=tools,
            max_output_tokens=4096,
            store=False,
        )
        receipts.append(ResponseTurn(model, response))
        if response.status != "completed":
            break
        turn = await adapter.execute(response, expected_revisions=observed.revisions)
        history.extend(current)
        history.extend(turn.messages)
        if not turn.results or any(
            result.halt or result.interrupted for result in turn.results
        ):
            break
    return receipts
