import asyncio
import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from openai import APITimeoutError, AsyncOpenAI
from openai.types.responses.response_usage import ResponseUsage

from examples.mujoco_sim.benchmark_budget import RATES, BudgetedResponses


def test_cost_counts_cache_writes_once() -> None:
    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 300},
            "output_tokens": 100,
            "output_tokens_details": {"reasoning_tokens": 10},
            "total_tokens": 1100,
        }
    )
    assert RATES["gpt-6.2-sol"].cost(usage) == Decimal("0.00277")


def test_budget_refuses_generation_when_reservation_would_exceed_cap() -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/responses/input_tokens"
        return httpx2.Response(
            200, json={"object": "response.input_tokens", "input_tokens": 1000}
        )

    async def run() -> None:
        async with AsyncOpenAI(
            api_key="local-test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        ) as client:
            budget = BudgetedResponses(client)
            budget.committed_usd = Decimal("2.99")
            with pytest.raises(RuntimeError, match="next request could exceed"):
                await budget.create(
                    model="gpt-6.2-sol",
                    input=[{"role": "user", "content": "test"}],
                    max_output_tokens=4096,
                    store=False,
                )
            assert budget.responses == 0
            assert budget.committed_usd == Decimal("2.99")

    asyncio.run(run())


def test_interrupted_request_keeps_durable_reservation(tmp_path: Path) -> None:
    ledger = tmp_path / "spend.jsonl"

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/responses/input_tokens":
            return httpx2.Response(
                200, json={"object": "response.input_tokens", "input_tokens": 1000}
            )
        assert json.loads(ledger.read_text())["event"] == "reserved"
        raise httpx2.ReadTimeout("Provider disconnected")

    async def run() -> None:
        async with AsyncOpenAI(
            api_key="local-test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        ) as client:
            budget = BudgetedResponses(client, ledger=ledger)
            with pytest.raises(APITimeoutError):
                await budget.create(
                    model="gpt-6.2-sol",
                    input=[{"role": "user", "content": "test"}],
                    max_output_tokens=4096,
                    store=False,
                )
            record = json.loads(ledger.read_text())
            assert Decimal(record["committed_usd"]) == budget.committed_usd
            assert budget.committed_usd > 0
            restarted = BudgetedResponses(client, ledger=ledger)
            assert restarted.committed_usd == budget.committed_usd

    asyncio.run(run())


def test_flex_receipt_and_phase_survive_budget_restart(tmp_path: Path) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/responses/input_tokens":
            return httpx2.Response(
                200, json={"object": "response.input_tokens", "input_tokens": 1000}
            )
        assert json.loads(request.content)["service_tier"] == "flex"
        return httpx2.Response(
            200,
            json={
                "id": "resp_local_test",
                "object": "response",
                "status": "completed",
                "output": [],
                "service_tier": "flex",
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                    },
                    "output_tokens": 100,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 1100,
                },
            },
        )

    async def run() -> None:
        async with AsyncOpenAI(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        ) as client:
            file = tmp_path / "spend.sqlite3"
            budget = BudgetedResponses(client, database=file, flex_luna=True)
            with budget.phase("twin"):
                await budget.create(
                    model="gpt-6-luna",
                    input=[{"role": "user", "content": "test"}],
                    max_output_tokens=100,
                    store=False,
                )
            resumed = BudgetedResponses(client, database=file, flex_luna=True)
            assert resumed.costs() == {"twin": Decimal("0.000075")}
            assert resumed.committed_usd == Decimal("0.000075")

    asyncio.run(run())
