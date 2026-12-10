import hashlib
import hmac
import json
import os
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from .planner import PlannerResult, render_markdown
from .store import Store

OPERATIONS = {"notion": "create_page", "github": "create_issue"}


class ReviewConflict(Exception):
    pass


class OutcomeUnknown(Exception):
    pass


@dataclass(frozen=True)
class ReviewSettings:
    reviewer: str = "local-reviewer"
    token: str = field(default="", repr=False)
    ttl_seconds: int = 900

    @classmethod
    def from_env(cls):
        return cls(
            reviewer=os.environ.get("PLANNER_REVIEWER", "local-reviewer"),
            token=os.environ.get("PLANNER_REVIEW_TOKEN", ""),
        )

    def authorizes(self, token: str) -> bool:
        return bool(self.token and self.reviewer) and hmac.compare_digest(
            self.token.encode(), token.encode()
        )

    def allows_reviewer(self, reviewer: str | None) -> bool:
        return bool(self.token and self.reviewer) and reviewer == self.reviewer


def delivery_payload(draft: dict, evidence: list[dict], required: list[dict] | None = None) -> dict:
    try:
        result = PlannerResult.model_validate(draft)
        result.validate_evidence(evidence)
        result.validate_policy_scope(required or [])
    except ValueError:
        raise ReviewConflict("invalid_draft") from None
    if result.status != "draft" or result.prd is None:
        raise ReviewConflict("draft_required")
    return {"title": result.prd.problem[:120], "body": render_markdown(result, evidence)}


def snapshot_hash(run_id: UUID, version: int, adapter: str, operation: str, target: str, payload: dict) -> str:
    snapshot = json.dumps(
        [str(run_id), version, adapter, operation, target, payload],
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(snapshot.encode()).hexdigest()


class FakeAdapter:
    async def deliver(self, conn, *, key: str, review: dict) -> UUID:
        await conn.execute("""
            INSERT INTO fake_deliveries (execution_key, id, adapter, operation, target, payload)
            VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (execution_key) DO NOTHING
        """, (key, uuid4(), review["adapter"], review["operation"], review["target"], Jsonb(review["payload"])))
        result = await self.lookup(conn, key=key, review=review)
        if result is None:
            raise OutcomeUnknown
        return result

    async def lookup(self, conn, *, key: str, review: dict) -> UUID | None:
        cursor = await conn.execute("""
            SELECT id FROM fake_deliveries
            WHERE execution_key = %s AND adapter = %s AND operation = %s
              AND target = %s AND payload = %s
        """, (key, review["adapter"], review["operation"], review["target"], Jsonb(review["payload"])))
        row = await cursor.fetchone()
        return row["id"] if row else None


class Reviews:
    def __init__(self, store: Store, settings: ReviewSettings, adapter: FakeAdapter | None = None):
        self.store = store
        self.settings = settings
        self.adapter = adapter if adapter is not None else FakeAdapter()

    async def request(self, run_id: UUID, version: int, adapter: str, target: str) -> dict:
        operation = OPERATIONS[adapter]
        async with await self.store.connect() as conn:
            cursor = await conn.execute("SELECT id FROM runs WHERE id = %s FOR UPDATE", (run_id,))
            if await cursor.fetchone() is None:
                raise LookupError
            payload = await self.current_payload(conn, run_id, version)
            if payload is None:
                raise ReviewConflict("draft_version_conflict")
            digest = snapshot_hash(run_id, version, adapter, operation, target, payload)
            await conn.execute("""
                UPDATE approvals SET status = 'expired'
                WHERE run_id = %s AND content_hash = %s AND status = 'pending_review'
                  AND expires_at <= clock_timestamp()
            """, (run_id, digest))
            cursor = await conn.execute("""
                SELECT approval.id
                FROM approvals AS approval
                LEFT JOIN approval_executions AS execution ON execution.approval_id = approval.id
                WHERE approval.run_id = %s AND approval.content_hash = %s
                  AND (
                      (approval.expires_at > clock_timestamp()
                       AND (approval.status = 'pending_review' OR execution.status = 'queued'))
                      OR execution.status IN ('succeeded', 'review_required')
                  )
                ORDER BY approval.created_at DESC LIMIT 1
            """, (run_id, digest))
            row = await cursor.fetchone()
            approval_id = row["id"] if row else uuid4()
            if row is None:
                await conn.execute("""
                    INSERT INTO approvals (id, run_id, draft_version, status, adapter, operation,
                                           target, payload, content_hash, requested_by, expires_at)
                    VALUES (%s, %s, %s, 'pending_review', %s, %s, %s, %s, %s, %s,
                            clock_timestamp() + %s * interval '1 second')
                """, (approval_id, run_id, version, adapter, operation, target, Jsonb(payload),
                      digest, self.settings.reviewer, self.settings.ttl_seconds))
            return await self.read(conn, approval_id)

    async def get(self, approval_id: UUID) -> dict:
        async with await self.store.connect() as conn:
            await self.expire(conn, approval_id)
            return await self.read(conn, approval_id)

    async def decide(self, approval_id: UUID, decision: str, reviewed_hash: str) -> dict:
        async with await self.store.connect() as conn:
            cursor = await conn.execute("""
                SELECT run.id
                FROM runs AS run JOIN approvals AS approval ON approval.run_id = run.id
                WHERE approval.id = %s FOR UPDATE OF run
            """, (approval_id,))
            if await cursor.fetchone() is None:
                raise LookupError
            await self.expire(conn, approval_id)
            review = await self.read(conn, approval_id)
            if not hmac.compare_digest(review["content_hash"], reviewed_hash):
                raise ReviewConflict("reviewed_content_mismatch")
            if review["status"] == decision and review["reviewer"] == self.settings.reviewer:
                return review
            if review["status"] != "pending_review":
                return review
            if await self.content_changed(conn, review):
                raise ReviewConflict("draft_version_or_content_changed")
            cursor = await conn.execute("""
                UPDATE approvals SET status = %s, reviewer = %s, decided_at = clock_timestamp()
                WHERE id = %s AND status = 'pending_review' AND expires_at > clock_timestamp()
                RETURNING id
            """, (decision, self.settings.reviewer, approval_id))
            if await cursor.fetchone() is None:
                await self.expire(conn, approval_id)
            elif decision == "approved":
                await conn.execute("""
                    INSERT INTO approval_executions (approval_id, execution_key, status)
                    VALUES (%s, %s, 'queued')
                """, (approval_id, review["content_hash"]))
            return await self.read(conn, approval_id)

    async def execute_next(self) -> bool:
        async with await self.store.connect() as conn:
            cursor = await conn.execute("""
                SELECT execution.approval_id
                FROM approval_executions AS execution
                JOIN approvals AS approval ON approval.id = execution.approval_id
                JOIN runs AS run ON run.id = approval.run_id
                WHERE execution.status = 'queued'
                ORDER BY execution.created_at, execution.approval_id
                FOR UPDATE OF run SKIP LOCKED LIMIT 1
            """)
            job = await cursor.fetchone()
            if job is None:
                return False
            review = await self.read(conn, job["approval_id"])
            if review["execution_status"] != "queued":
                return False
            reason = None
            if review["status"] != "approved" or not self.settings.allows_reviewer(review["reviewer"]):
                reason = "reviewer_not_authorized"
            elif review["execution_key"] != review["content_hash"] or await self.content_changed(conn, review):
                reason = "draft_version_or_content_changed"
            cursor = await conn.execute(
                "SELECT expires_at > clock_timestamp() AS valid FROM approvals WHERE id = %s",
                (review["id"],),
            )
            if reason is None and not (await cursor.fetchone())["valid"]:
                reason = "approval_expired"
            if reason is not None:
                await self.finish_execution(conn, review["id"], "cancelled", reason=reason)
                return True

            key = review["execution_key"]
            try:
                result = await self.adapter.deliver(conn, key=key, review=review)
            except OutcomeUnknown:
                try:
                    result = await self.adapter.lookup(conn, key=key, review=review)
                except OutcomeUnknown:
                    result = None
            if result is None:
                await self.finish_execution(conn, review["id"], "review_required", reason="delivery_unconfirmed")
            else:
                await self.finish_execution(conn, review["id"], "succeeded", result_id=result)
            return True

    async def read(self, conn, approval_id: UUID) -> dict:
        cursor = await conn.execute("""
            SELECT approval.*, execution.execution_key, execution.status AS execution_status,
                   execution.reason AS execution_reason, execution.result_id
            FROM approvals AS approval
            LEFT JOIN approval_executions AS execution ON execution.approval_id = approval.id
            WHERE approval.id = %s AND approval.payload IS NOT NULL
        """, (approval_id,))
        review = await cursor.fetchone()
        if review is None:
            raise LookupError
        return review

    async def expire(self, conn, approval_id: UUID) -> None:
        await conn.execute("""
            UPDATE approvals SET status = 'expired'
            WHERE id = %s AND status = 'pending_review' AND expires_at <= clock_timestamp()
        """, (approval_id,))

    async def current_payload(self, conn, run_id: UUID, version: int) -> dict | None:
        cursor = await conn.execute("""
            SELECT draft.result, run.outcome
            FROM runs AS run JOIN draft_versions AS draft ON draft.run_id = run.id
            WHERE run.id = %s AND run.status = 'completed' AND draft.version = %s
              AND NOT EXISTS (
                  SELECT 1 FROM draft_versions AS newer
                  WHERE newer.run_id = run.id AND newer.version > draft.version
              )
        """, (run_id, version))
        row = await cursor.fetchone()
        if row is None:
            return None
        outcome = row["outcome"]
        return delivery_payload(row["result"], outcome["evidence"], outcome.get("required_policies"))

    async def content_changed(self, conn, review: dict) -> bool:
        if OPERATIONS.get(review["adapter"]) != review["operation"]:
            return True
        try:
            payload = await self.current_payload(conn, review["run_id"], review["draft_version"])
        except ReviewConflict:
            return True
        if payload is None or payload != review["payload"]:
            return True
        digest = snapshot_hash(
            review["run_id"], review["draft_version"], review["adapter"],
            review["operation"], review["target"], payload,
        )
        return not hmac.compare_digest(digest, review["content_hash"])

    async def finish_execution(self, conn, approval_id: UUID, status: str, *, reason=None, result_id=None) -> None:
        await conn.execute("""
            UPDATE approval_executions
            SET status = %s, reason = %s, result_id = %s, finished_at = clock_timestamp()
            WHERE approval_id = %s
        """, (status, reason, result_id, approval_id))
