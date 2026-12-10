from dataclasses import dataclass
from importlib.resources import files
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .agent import RunResult, configured_model
from .planner import PROMPT_VERSION, PlannerResult

SCHEMA_VERSION = 1
SUCCESS_REASONS = {"completed", "needs_clarification"}


class LeaseLost(Exception):
    pass


class DraftConflict(Exception):
    pass


@dataclass(frozen=True)
class Claim:
    id: UUID
    token: UUID
    request: str
    model: str
    prompt_version: str
    policy_project: str | None
    embedding_model: str | None


class Store:
    def __init__(self, dsn: str):
        self.dsn = dsn

    async def connect(self):
        return await AsyncConnection.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    async def migrate(self) -> None:
        migrations = files("product_planner").joinpath("migrations")
        async with await self.connect() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(735041261)")
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now()
                )
            """)
            applied = await conn.execute("SELECT name FROM schema_migrations")
            names = {row["name"] for row in await applied.fetchall()}
            for migration in sorted(migrations.iterdir(), key=lambda path: path.name):
                if migration.name.endswith(".sql") and migration.name not in names:
                    await conn.execute(migration.read_text(encoding="utf-8"))
                    await conn.execute(
                        "INSERT INTO schema_migrations (name) VALUES (%s)", (migration.name,)
                    )

    async def enqueue(
        self, request: str, *, policy_project: str | None = None, embedding_model: str | None = None
    ) -> dict:
        model = configured_model(rag=bool(policy_project and embedding_model))
        async with await self.connect() as conn:
            cursor = await conn.execute("""
                INSERT INTO runs (id, request, model, prompt_version, status, policy_project, embedding_model)
                VALUES (%s, %s, %s, %s, 'queued', %s, %s)
                RETURNING id, status, created_at
            """, (uuid4(), request, model, PROMPT_VERSION, policy_project, embedding_model))
            return await cursor.fetchone()

    async def claim(self, lease_seconds: float = 195) -> Claim | None:
        token = uuid4()
        async with await self.connect() as conn:
            cursor = await conn.execute("""
                WITH candidate AS (
                    SELECT id FROM runs
                    WHERE status = 'queued'
                       OR (status = 'running' AND lease_until <= clock_timestamp())
                    ORDER BY created_at, id
                    FOR UPDATE SKIP LOCKED LIMIT 1
                )
                UPDATE runs AS run
                SET status = 'running', lease_token = %s,
                    lease_until = clock_timestamp() + %s * interval '1 second'
                FROM candidate WHERE run.id = candidate.id
                RETURNING run.id, run.request, run.model, run.prompt_version, run.policy_project, run.embedding_model
            """, (token, lease_seconds))
            row = await cursor.fetchone()
            return Claim(token=token, **row) if row else None

    async def events(self, run_id: UUID) -> list[dict]:
        async with await self.connect() as conn:
            cursor = await conn.execute("""
                SELECT seq, kind, payload FROM run_events WHERE run_id = %s ORDER BY seq
            """, (run_id,))
            return await cursor.fetchall()

    async def append(self, claim: Claim, seq: int, kind: str, payload: dict) -> None:
        async with await self.connect() as conn:
            await self.lock_lease(conn, claim)
            await conn.execute("""
                INSERT INTO run_events (run_id, seq, kind, payload) VALUES (%s, %s, %s, %s)
            """, (claim.id, seq, kind, Jsonb(payload)))

    async def lock_lease(self, conn, claim: Claim) -> None:
        cursor = await conn.execute("""
            SELECT id FROM runs
            WHERE id = %s AND status = 'running' AND lease_token = %s
              AND lease_until > clock_timestamp()
            FOR UPDATE
        """, (claim.id, claim.token))
        if await cursor.fetchone() is None:
            raise LeaseLost

    async def finish(self, claim: Claim, run: RunResult) -> None:
        status = run.reason if run.reason in SUCCESS_REASONS else "failed"
        result = run.planner_result
        outcome = {
            "reason": run.reason,
            "model_calls": run.model_calls,
            "tool_calls": run.tool_calls,
            "evidence": run.evidence,
            "required_policies": run.required_policies,
            "validation_error_count": len(run.validation_errors),
        }
        if result is not None and result.status == "needs_clarification":
            outcome["clarification"] = result.model_dump(mode="json")

        async with await self.connect() as conn:
            await self.lock_lease(conn, claim)
            if status == "completed" and result is not None and result.status == "draft":
                await self.insert_draft(conn, claim.id, 1, result)
            await conn.execute("""
                INSERT INTO run_events (run_id, seq, kind, payload)
                SELECT %s, COALESCE(max(seq), 0) + 1, 'finished', %s
                FROM run_events WHERE run_id = %s
            """, (claim.id, Jsonb({"reason": run.reason}), claim.id))
            await conn.execute("""
                UPDATE runs SET status = %s, outcome = %s, lease_token = NULL, lease_until = NULL
                WHERE id = %s
            """, (status, Jsonb(outcome), claim.id))

    async def get(self, run_id: UUID) -> dict | None:
        async with await self.connect() as conn:
            cursor = await conn.execute("""
                SELECT run.id, run.request, run.model, run.prompt_version, run.status,
                       run.policy_project, run.embedding_model,
                       run.outcome, run.created_at, COALESCE(drafts.versions, '[]'::jsonb) AS drafts
                FROM runs AS run
                LEFT JOIN LATERAL (
                    SELECT jsonb_agg(to_jsonb(draft) - 'run_id' ORDER BY draft.version) AS versions
                    FROM draft_versions AS draft WHERE draft.run_id = run.id
                ) AS drafts ON true
                WHERE run.id = %s
            """, (run_id,))
            return await cursor.fetchone()

    async def revise(self, run_id: UUID, base_version: int, result: PlannerResult) -> dict:
        async with await self.connect() as conn:
            cursor = await conn.execute(
                "SELECT status, outcome FROM runs WHERE id = %s FOR UPDATE", (run_id,)
            )
            run = await cursor.fetchone()
            if run is None:
                raise LookupError
            if run["status"] != "completed" or result.status != "draft":
                raise DraftConflict
            cursor = await conn.execute(
                "SELECT max(version) AS version FROM draft_versions WHERE run_id = %s", (run_id,)
            )
            if (await cursor.fetchone())["version"] != base_version:
                raise DraftConflict
            result.validate_evidence(run["outcome"]["evidence"])
            result.validate_policy_scope(run["outcome"].get("required_policies", []))
            return await self.insert_draft(conn, run_id, base_version + 1, result)

    async def insert_draft(self, conn, run_id: UUID, version: int, result: PlannerResult) -> dict:
        cursor = await conn.execute("""
            INSERT INTO draft_versions (run_id, version, schema_version, result)
            VALUES (%s, %s, %s, %s)
            RETURNING version, schema_version, result, created_at
        """, (run_id, version, SCHEMA_VERSION, Jsonb(result.model_dump(mode="json"))))
        return await cursor.fetchone()
