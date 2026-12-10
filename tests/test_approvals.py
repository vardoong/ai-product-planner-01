import asyncio
import os
from copy import deepcopy
from uuid import uuid4

import httpx
import pytest
from psycopg import AsyncConnection, sql
from psycopg.conninfo import make_conninfo

from product_planner.agent import RunResult, RunSettings
from product_planner.api import create_app
from product_planner.approvals import FakeAdapter, OutcomeUnknown, ReviewSettings, Reviews
from product_planner.planner import PlannerResult
from product_planner.store import Store
from test_planner import DRAFT

pytestmark = pytest.mark.skipif(
    not os.environ.get("PLANNER_TEST_DATABASE_URL"),
    reason="PLANNER_TEST_DATABASE_URL is required for PostgreSQL integration tests",
)

SETTINGS = ReviewSettings(reviewer="test-reviewer", token="test-only-token")
HEADERS = {"Authorization": f"Bearer {SETTINGS.token}"}


async def with_database(scenario):
    dsn = os.environ["PLANNER_TEST_DATABASE_URL"]
    schema = f"planner_test_{uuid4().hex}"
    async with await AsyncConnection.connect(dsn, autocommit=True) as admin:
        await admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            store = Store(make_conninfo(dsn, options=f"-c search_path={schema}"))
            await store.migrate()
            queued = await store.enqueue("이용자 예약 취소 안내")
            claim = await store.claim()
            assert claim.id == queued["id"]
            await store.finish(claim, RunResult(
                claim.request, RunSettings(), reason="completed",
                evidence=[{
                    "policy_id": "REFUND-001", "version": "1.0",
                    "body": DRAFT["evidence"][0]["quote"],
                }],
                planner_result=PlannerResult.model_validate(DRAFT),
            ))
            app = create_app(store, review_settings=SETTINGS)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", headers=HEADERS
            ) as api:
                await scenario(store, api, claim.id)
        finally:
            await admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


async def request(api, run_id, target, *, version=1, adapter="github"):
    response = await api.post(f"/runs/{run_id}/approvals", json={
        "draft_version": version, "adapter": adapter, "target": target,
    })
    assert response.status_code == 201, response.text
    return response.json()


async def decide(api, review, decision="approved", **kwargs):
    return await api.post(f"/approvals/{review['id']}/decision", json={
        "decision": decision, "content_hash": review["content_hash"],
    }, **kwargs)


async def get_review(api, review):
    response = await api.get(f"/approvals/{review['id']}")
    assert response.status_code == 200
    return response.json()


async def expire(store, review):
    async with await store.connect() as conn:
        await conn.execute(
            "UPDATE approvals SET expires_at = clock_timestamp() WHERE id = %s", (review["id"],)
        )


async def deliveries(store):
    async with await store.connect() as conn:
        cursor = await conn.execute("SELECT * FROM fake_deliveries ORDER BY created_at")
        return await cursor.fetchall()


async def authorization_scenario(store, api, run_id):
    reviews = Reviews(store, SETTINGS)
    assert (await api.get("/review")).status_code == 200
    pending = await request(api, run_id, "example/pending")
    assert pending["status"] == "pending_review"
    assert pending["operation"] == "create_issue"
    assert "전액 환불" in pending["payload"]["body"]
    assert (await decide(api, pending, headers={"Authorization": "Bearer wrong"})).status_code == 401
    assert (await decide(api, {**pending, "content_hash": "0" * 64})).status_code == 409
    assert not await reviews.execute_next()

    rejected = await request(api, run_id, "example/rejected")
    assert (await decide(api, rejected, "rejected")).json()["status"] == "rejected"
    assert (await decide(api, rejected)).status_code == 409
    assert not await reviews.execute_next()

    expired = await request(api, run_id, "example/expired")
    await expire(store, expired)
    assert (await decide(api, expired)).status_code == 409
    assert (await get_review(api, expired))["status"] == "expired"

    queued = await request(api, run_id, "example/expiry-in-queue")
    assert (await decide(api, queued)).json()["execution_status"] == "queued"
    await expire(store, queued)
    assert await reviews.execute_next()
    assert (await get_review(api, queued))["execution_reason"] == "approval_expired"

    unauthorized = await request(api, run_id, "example/unauthorized-at-execution")
    assert (await decide(api, unauthorized)).status_code == 200
    changed_settings = ReviewSettings(reviewer="new-reviewer", token="new-test-token")
    assert await Reviews(store, changed_settings).execute_next()
    assert (await get_review(api, unauthorized))["execution_reason"] == "reviewer_not_authorized"

    tampered = await request(api, run_id, "example/tampered")
    assert (await decide(api, tampered)).status_code == 200
    async with await store.connect() as conn:
        await conn.execute("UPDATE approvals SET target = 'changed' WHERE id = %s", (tampered["id"],))
    assert await reviews.execute_next()
    assert (await get_review(api, tampered))["execution_reason"] == "draft_version_or_content_changed"

    old = await request(api, run_id, "example/old")
    assert (await decide(api, old)).status_code == 200
    revised = deepcopy(DRAFT)
    revised["prd"]["goals"].append("기존 안내의 표현을 개선한다.")
    assert (await api.post(f"/runs/{run_id}/drafts", json={
        "base_version": 1, "result": revised,
    })).status_code == 201
    assert (await decide(api, pending)).status_code == 409
    assert await reviews.execute_next()
    assert (await get_review(api, old))["execution_reason"] == "draft_version_or_content_changed"
    assert await deliveries(store) == []

    new = await request(api, run_id, "example/old", version=2, adapter="notion")
    assert new["content_hash"] != old["content_hash"]
    assert new["operation"] == "create_page"
    assert (await decide(api, new)).status_code == 200
    assert await reviews.execute_next()
    rows = await deliveries(store)
    assert len(rows) == 1
    assert rows[0]["payload"] == new["payload"]
    assert rows[0]["target"] == new["target"]


def test_approval_revision_authorization_and_expiration():
    asyncio.run(with_database(authorization_scenario))


class LostResponse(FakeAdapter):
    async def deliver(self, conn, **kwargs):
        await super().deliver(conn, **kwargs)
        raise OutcomeUnknown


class UnconfirmedDelivery(FakeAdapter):
    async def deliver(self, conn, **kwargs):
        raise OutcomeUnknown


class InterruptedDelivery(FakeAdapter):
    async def deliver(self, conn, **kwargs):
        await super().deliver(conn, **kwargs)
        raise asyncio.CancelledError


async def retry_scenario(store, api, run_id):
    first, duplicate = await asyncio.gather(*(
        request(api, run_id, "example/same") for _ in range(2)
    ))
    assert first["id"] == duplicate["id"]
    approvals = await asyncio.gather(*(decide(api, first) for _ in range(2)))
    assert all(approval.status_code == 200 for approval in approvals)

    interrupted = Reviews(store, SETTINGS, InterruptedDelivery())
    with pytest.raises(asyncio.CancelledError):
        await interrupted.execute_next()
    assert await deliveries(store) == []
    recovering = Reviews(store, SETTINGS, LostResponse())
    assert sorted(await asyncio.gather(*(recovering.execute_next() for _ in range(2)))) == [False, True]
    completed = await get_review(api, first)
    rows = await deliveries(store)
    assert completed["execution_status"] == "succeeded"
    assert len(rows) == 1
    assert completed["result_id"] == str(rows[0]["id"])
    assert (await decide(api, first)).json()["result_id"] == completed["result_id"]
    assert not await recovering.execute_next()

    second = await request(api, run_id, "example/unconfirmed")
    assert (await decide(api, second)).status_code == 200
    assert await Reviews(store, SETTINGS, UnconfirmedDelivery()).execute_next()
    assert (await get_review(api, second))["execution_status"] == "review_required"
    assert (await request(api, run_id, "example/unconfirmed"))["id"] == second["id"]
    assert not await recovering.execute_next()
    assert len(await deliveries(store)) == 1


def test_approval_outbox_recovery_and_idempotency():
    asyncio.run(with_database(retry_scenario))
