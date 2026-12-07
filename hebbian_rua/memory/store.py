import sqlite3
import time
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from pydantic import JsonValue

from .models import AdvisoryFact, EpisodeTrace, IndexedFailure, SkillBailout, TraceStep


class MemoryStore:
    def __init__(self, path: Path = Path(".rua/memory.sqlite3")) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY, task TEXT NOT NULL, workspace TEXT NOT NULL,
                    success INTEGER CHECK (success IN (0, 1)),
                    distillation_claim_ns INTEGER, draft_id TEXT
                );
                CREATE INDEX IF NOT EXISTS episode_task ON episodes (workspace, task);
                CREATE TABLE IF NOT EXISTS recovery_sources (
                    episode TEXT PRIMARY KEY REFERENCES episodes(id),
                    source TEXT NOT NULL REFERENCES episodes(id)
                );
                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY, episode TEXT NOT NULL REFERENCES episodes(id),
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS episode_steps ON steps (episode, id);
                CREATE TABLE IF NOT EXISTS skill_bailouts (
                    episode TEXT NOT NULL REFERENCES episodes(id),
                    turn INTEGER NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (episode, turn)
                );
                CREATE TABLE IF NOT EXISTS failures (
                    step INTEGER NOT NULL REFERENCES steps(id), outcome TEXT NOT NULL,
                    PRIMARY KEY (outcome, step)
                );
                CREATE TABLE IF NOT EXISTS facts (
                    workspace TEXT NOT NULL, key TEXT NOT NULL, observed_ns INTEGER NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY (workspace, key)
                );
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, isolation_level="IMMEDIATE")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def start(
        self, task: str, workspace: str, *, recovery_source: str | None = None
    ) -> str:
        if not task.strip() or not workspace.strip():
            raise ValueError("An episode requires a task and a workspace identity")
        episode_id = uuid4().hex
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO episodes (id, task, workspace) VALUES (?, ?, ?)",
                (episode_id, task, workspace),
            )
            if recovery_source is not None:
                linked = connection.execute(
                    """
                    INSERT INTO recovery_sources (episode, source)
                    SELECT ?, id FROM episodes WHERE id = ? AND task = ? AND workspace = ?
                        AND success IS NOT NULL
                        AND EXISTS (SELECT 1 FROM skill_bailouts WHERE episode = ?)
                        AND NOT EXISTS (SELECT 1 FROM recovery_sources WHERE episode = ?)
                    """,
                    (
                        episode_id,
                        recovery_source,
                        task,
                        workspace,
                        recovery_source,
                        recovery_source,
                    ),
                )
                if not linked.rowcount:
                    raise ValueError(
                        "A recovery source must be a finished original episode with a skill bailout"
                    )
        return episode_id

    def append(
        self,
        episode: str,
        steps: Iterable[TraceStep],
        *,
        bailout: SkillBailout | None = None,
    ) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute(
                    "SELECT 1 FROM episodes WHERE id = ? AND success IS NULL",
                    (episode,),
                ).fetchone()
                is None
            ):
                raise ValueError(f"Episode {episode} is unknown or already finished")
            for step in steps:
                row = connection.execute(
                    "INSERT INTO steps (episode, payload) VALUES (?, ?)",
                    (episode, step.model_dump_json()),
                )
                connection.executemany(
                    "INSERT INTO failures (step, outcome) VALUES (?, ?)",
                    (
                        (row.lastrowid, outcome)
                        for outcome in {
                            command.outcome
                            for command in step.commands
                            if command.outcome is not None
                            and command.outcome != "completed"
                        }
                    ),
                )
            if bailout is not None:
                connection.execute(
                    "INSERT INTO skill_bailouts (episode, turn, payload) VALUES (?, ?, ?)",
                    (episode, bailout.turn, bailout.model_dump_json()),
                )

    def finish(self, episode: str, *, success: bool) -> None:
        with closing(self._connect()) as connection, connection:
            updated = connection.execute(
                "UPDATE episodes SET success = ? WHERE id = ? AND success IS NULL",
                (success, episode),
            )
            if not updated.rowcount:
                raise ValueError(f"Episode {episode} is unknown or already finished")

    def trace(self, episode: str) -> EpisodeTrace:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN")
            return self._trace(connection, episode)

    def _trace(self, connection: sqlite3.Connection, episode: str) -> EpisodeTrace:
        head = connection.execute(
            "SELECT task, workspace, success FROM episodes WHERE id = ?", (episode,)
        ).fetchone()
        if head is None:
            raise KeyError(episode)
        steps = connection.execute(
            "SELECT payload FROM steps WHERE episode = ? ORDER BY id", (episode,)
        )
        bailouts = connection.execute(
            "SELECT payload FROM skill_bailouts WHERE episode = ? ORDER BY turn",
            (episode,),
        )
        source = connection.execute(
            "SELECT source FROM recovery_sources WHERE episode = ?", (episode,)
        ).fetchone()
        return EpisodeTrace(
            id=episode,
            task=head[0],
            workspace=head[1],
            success=head[2],
            steps=[TraceStep.model_validate_json(row[0]) for row in steps],
            bailouts=[SkillBailout.model_validate_json(row[0]) for row in bailouts],
            recovery_source=self._trace(connection, str(source[0])) if source else None,
        )

    def failures(
        self, *, workspace: str, task: str, outcome: str, limit: int = 20
    ) -> list[IndexedFailure]:
        if limit < 1:
            raise ValueError("The failure limit must be positive")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT episodes.id, steps.payload FROM failures
                JOIN steps ON steps.id = failures.step
                JOIN episodes ON episodes.id = steps.episode
                WHERE episodes.workspace = ? AND episodes.task = ? AND failures.outcome = ?
                ORDER BY steps.id DESC LIMIT ?
                """,
                (workspace, task, outcome, limit),
            )
            return [
                IndexedFailure(
                    episode_id=row[0], step=TraceStep.model_validate_json(row[1])
                )
                for row in rows
            ]

    def save_fact(self, fact: AdvisoryFact) -> None:
        if fact.observed_unix_ns >= fact.expires_unix_ns:
            raise ValueError("A fact must expire after it was observed")
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO facts (workspace, key, observed_ns, payload) VALUES (?, ?, ?, ?)
                ON CONFLICT (workspace, key) DO UPDATE
                SET payload = excluded.payload, observed_ns = excluded.observed_ns
                WHERE excluded.observed_ns > facts.observed_ns
                """,
                (
                    fact.workspace,
                    fact.key,
                    fact.observed_unix_ns,
                    fact.model_dump_json(),
                ),
            )

    def advisory_priors(
        self,
        *,
        workspace: str,
        revisions: Mapping[str, int],
        live: Mapping[str, JsonValue],
        now_ns: int | None = None,
    ) -> dict[str, AdvisoryFact]:
        now = time.time_ns() if now_ns is None else now_ns
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT payload FROM facts WHERE workspace = ? ORDER BY key",
                (workspace,),
            )
            facts = (AdvisoryFact.model_validate_json(row[0]) for row in rows)
            return {
                fact.key: fact
                for fact in facts
                if fact.key not in live
                and fact.observed_unix_ns <= now < fact.expires_unix_ns
                and all(
                    revisions.get(arm) == revision
                    for arm, revision in fact.revisions.items()
                )
            }

    def claim_distillation(self, episode: str) -> int | None:
        now = time.time_ns()
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                """
                UPDATE episodes SET distillation_claim_ns = ?
                WHERE id = ? AND success = 1 AND draft_id IS NULL
                AND (distillation_claim_ns IS NULL OR distillation_claim_ns < ?)
                RETURNING distillation_claim_ns
                """,
                (now, episode, now - 600 * 10**9),
            ).fetchone()
            return None if row is None else int(row[0])

    def release_distillation(self, episode: str, claim: int, draft: str | None) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                UPDATE episodes SET draft_id = ?, distillation_claim_ns = NULL
                WHERE id = ? AND distillation_claim_ns = ?
                """,
                (draft, episode, claim),
            )
