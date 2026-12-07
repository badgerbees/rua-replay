import json
import os
import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from openai import AsyncOpenAI, omit
from openai.types.responses import (
    Response,
    ResponseInputItemParam,
    ResponseTextConfigParam,
    ToolParam,
)
from openai.types.responses.input_token_count_params import Text
from openai.types.responses.response_usage import ResponseUsage

MILLION = 1_000_000
CAP_USD = Decimal("3")
SHORT_CONTEXT_LIMIT = 272_000


@dataclass(frozen=True)
class Rates:
    input: Decimal
    cached: Decimal
    output: Decimal

    def upper_bound(self, input_tokens: int, max_output_tokens: int) -> Decimal:
        return (
            input_tokens * self.input * Decimal("2.5") + max_output_tokens * self.output
        ) / MILLION

    def cost(self, usage: ResponseUsage) -> Decimal:
        details = usage.input_tokens_details
        cached = details.cached_tokens
        writes = details.cache_write_tokens
        long_writes = details.cache_write_tokens_details
        long_tokens = 0 if long_writes is None else long_writes.ttl_12h_tokens
        ordinary = usage.input_tokens - cached - writes
        if (
            min(
                ordinary, cached, writes - long_tokens, long_tokens, usage.output_tokens
            )
            < 0
        ):
            raise RuntimeError("OpenAI returned inconsistent token usage")
        return (
            ordinary * self.input
            + cached * self.cached
            + (writes - long_tokens) * self.input * Decimal("1.25")
            + long_tokens * self.input * Decimal("2.5")
            + usage.output_tokens * self.output
        ) / MILLION


# Published OpenAI standard short-context rates in USD per million tokens.
RATES = {
    "gpt-6.2-sol": Rates(Decimal("2"), Decimal("0.10"), Decimal("10")),
    "gpt-6-luna": Rates(Decimal("0.10"), Decimal("0.01"), Decimal("0.50")),
}


class BudgetedResponses:
    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        ledger: Path | None = None,
        database: Path | None = None,
        flex_luna: bool = False,
        cap_usd: Decimal | None = CAP_USD,
    ) -> None:
        self.client = client.with_options(max_retries=0)
        self.ledger = ledger
        self.database = database
        self.flex_luna = flex_luna
        self.cap_usd = cap_usd
        self._phase = ContextVar("spend_phase", default="runtime")
        self.committed_usd = Decimal(0)
        self.responses = 0
        if ledger is not None and ledger.exists():
            for line in ledger.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.committed_usd = Decimal(record["committed_usd"])
                self.responses = int(record["responses"])
        if database is not None:
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute("""CREATE TABLE IF NOT EXISTS api_spend (
                    request TEXT PRIMARY KEY, phase TEXT NOT NULL, model TEXT NOT NULL,
                    tier TEXT NOT NULL, reservation_usd TEXT NOT NULL, settled_usd TEXT
                )""")
                rows = connection.execute(
                    "SELECT reservation_usd, settled_usd FROM api_spend"
                )
                self.committed_usd = sum(
                    (Decimal(paid or reserve) for reserve, paid in rows), Decimal(0)
                )

    @contextmanager
    def phase(self, name: str) -> Generator[None]:
        token = self._phase.set(name)
        try:
            yield
        finally:
            self._phase.reset(token)

    def costs(self) -> dict[str, Decimal]:
        if self.database is None:
            return {}
        totals: dict[str, Decimal] = {}
        with closing(sqlite3.connect(self.database)) as connection:
            for phase, cost in connection.execute(
                "SELECT phase, settled_usd FROM api_spend WHERE settled_usd IS NOT NULL"
            ):
                totals[phase] = totals.get(phase, Decimal(0)) + Decimal(cost)
        return totals

    def response_cost(self, model: str, response: Response) -> Decimal:
        if response.usage is None:
            raise RuntimeError("OpenAI did not return a billing receipt")
        return RATES[model].cost(response.usage) * (
            Decimal("0.5") if response.service_tier == "flex" else Decimal(1)
        )

    def _reserve(self, request_id: str, model: str, tier: str, amount: Decimal) -> None:
        if self.database is not None:
            with closing(sqlite3.connect(self.database)) as connection, connection:
                connection.execute(
                    "INSERT INTO api_spend VALUES (?, ?, ?, ?, ?, NULL)",
                    (request_id, self._phase.get(), model, tier, str(amount)),
                )

    def _settle(self, request_id: str, tier: str, amount: Decimal) -> None:
        if self.database is not None:
            with closing(sqlite3.connect(self.database)) as connection, connection:
                connection.execute(
                    "UPDATE api_spend SET tier = ?, settled_usd = ? WHERE request = ?",
                    (tier, str(amount), request_id),
                )

    def _record(self, event: str, model: str, amount: Decimal) -> None:
        if self.ledger is None:
            return
        record = json.dumps(
            {
                "event": event,
                "model": model,
                "amount_usd": str(amount),
                "committed_usd": str(self.committed_usd),
                "responses": self.responses,
            }
        )
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(record + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    async def create(
        self,
        *,
        model: str,
        input: list[ResponseInputItemParam],
        max_output_tokens: int,
        store: bool,
        text: ResponseTextConfigParam | None = None,
        tools: list[ToolParam] | None = None,
    ) -> Response:
        rates = RATES[model]
        tier = "flex" if self.flex_luna and model == "gpt-6-luna" else "default"
        if self.cap_usd is not None and self.committed_usd >= self.cap_usd:
            raise RuntimeError(f"The benchmark reached its ${self.cap_usd} API cap")
        output_format = text.get("format") if text is not None else None
        count_text: Text | None = (
            None if output_format is None else {"format": output_format}
        )
        count = await self.client.responses.input_tokens.count(
            model=model, input=input, text=count_text, tools=tools
        )
        if count.input_tokens >= SHORT_CONTEXT_LIMIT:
            raise RuntimeError(
                "Benchmark input exceeds the short-context pricing range"
            )
        reservation = rates.upper_bound(count.input_tokens, max_output_tokens)
        if (
            self.cap_usd is not None
            and self.committed_usd + reservation >= self.cap_usd
        ):
            raise RuntimeError(
                f"The next request could exceed the ${self.cap_usd} API cap"
            )
        # WHY: Keep the reservation if no receipt arrives. The request may have billed.
        request_id = uuid4().hex
        self._reserve(request_id, model, tier, reservation)
        self.committed_usd += reservation
        self._record("reserved", model, reservation)
        response = await self.client.responses.create(
            model=model,
            input=input,
            text=text if text is not None else omit,
            tools=tools if tools is not None else omit,
            max_output_tokens=max_output_tokens,
            store=store,
            include=["reasoning.encrypted_content"],
            prompt_cache_options={"ttl": "30m"},
            service_tier=tier,
        )
        self.responses += 1
        usage = response.usage
        if usage is None or usage.input_tokens >= SHORT_CONTEXT_LIMIT:
            raise RuntimeError(
                "OpenAI did not return usable short-context billing data"
            )
        cost = self.response_cost(model, response)
        self._settle(request_id, response.service_tier or tier, cost)
        self.committed_usd += cost - reservation
        self._record("settled", model, cost)
        if cost > reservation:
            raise RuntimeError("Measured model cost exceeded its reservation")
        return response
