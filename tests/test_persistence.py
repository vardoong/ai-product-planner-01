import asyncio
import json
import os
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from ollama import ChatResponse, Message
from psycopg import AsyncConnection, sql
from psycopg.conninfo import make_conninfo

from product_planner.api import create_app
from product_planner.store import LeaseLost, Store
from product_planner.worker import process
from test_planner import DRAFT, SCOPED_REQUIREMENT, read_policy, reply, scoped_reply

pytestmark = pytest.mark.skipif(
    not os.environ.get("PLANNER_TEST_DATABASE_URL"),
    reason="PLANNER_TEST_DATABASE_URL is required for PostgreSQL integration tests",
)


async def scenario():
    dsn = os.environ["PLANNER_TEST_DATABASE_URL"]
    schema = f"planner_test_{uuid4().hex}"
    async with await AsyncConnection.connect(dsn, autocommit=True) as admin:
        await admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            store = Store(make_conninfo(dsn, options=f"-c search_path={schema}"))
            await asyncio.gather(store.migrate(), store.migrate())
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(store)),
                base_url="http://test",
            ) as api:
                queued = await api.post("/runs", json={"request": "이용자 환불 안내 개선"})
                assert queued.status_code == 202
                run_url = f"/runs/{queued.json()['id']}"
                async with await store.connect() as conn:
                    await conn.execute(
                        "UPDATE runs SET prompt_version = '1' WHERE id = %s", (queued.json()["id"],)
                    )
                claims = await asyncio.gather(store.claim(), store.claim())
                assert sum(claim is not None for claim in claims) == 1
                first = next(claim for claim in claims if claim is not None)
                started = asyncio.Event()

                async def interrupted_model(**kwargs):
                    if kwargs["messages"][-1]["role"] == "user":
                        return read_policy()
                    started.set()
                    await asyncio.Event().wait()

                worker = asyncio.create_task(
                    process(store, Mock(chat=AsyncMock(side_effect=interrupted_model)), first)
                )
                await asyncio.wait_for(started.wait(), timeout=5)
                worker.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await worker
                assert [event["kind"] for event in await store.events(first.id)] == ["model", "tool"]

                async with await store.connect() as conn:
                    await conn.execute(
                        "UPDATE runs SET lease_until = clock_timestamp() WHERE id = %s", (first.id,)
                    )
                recovered_store = Store(store.dsn)
                reclaimed = await recovered_store.claim()
                assert reclaimed.id == first.id
                assert reclaimed.token != first.token
                with pytest.raises(LeaseLost):
                    await store.append(first, 3, "model", {})

                recovered_model = Mock(chat=AsyncMock(
                    side_effect=[reply(), reply(json.dumps(DRAFT))]
                ))
                await process(recovered_store, recovered_model, reclaimed)
                assert recovered_model.chat.await_count == 2
                with pytest.raises(LeaseLost):
                    await process(store, Mock(chat=AsyncMock()), first)
                assert await store.claim() is None

                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=create_app(Store(store.dsn))),
                    base_url="http://restarted",
                ) as restarted:
                    response = await restarted.get(run_url)
                    assert response.status_code == 200
                    run = response.json()
                    assert run["status"] == "completed"
                    assert run["prompt_version"] == "1"
                    assert [draft["version"] for draft in run["drafts"]] == [1]
                    assert run["drafts"][0]["result"]["evidence"][0]["policy_id"] == "REFUND-001"
                    assert run["outcome"]["model_calls"] == 3
                    assert [event["seq"] for event in await store.events(first.id)] == list(range(1, 6))

                    changes = await asyncio.gather(*(
                        restarted.post(
                            f"{run_url}/drafts", json={"base_version": 1, "result": DRAFT}
                        )
                        for _ in range(2)
                    ))
                    assert sorted(change.status_code for change in changes) == [201, 409]
                    revised = (await restarted.get(run_url)).json()
                    assert [draft["version"] for draft in revised["drafts"]] == [1, 2]
        finally:
            await admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_concurrent_claim_restart_and_draft_revision():
    asyncio.run(scenario())


def test_pgvector_filters_scopes_versions_and_replays_only_current_sources(tmp_path):
    asyncio.run(search_scenario(tmp_path))


async def search_scenario(tmp_path):
    from types import SimpleNamespace

    from product_planner.planner import PlannerResult, render_markdown
    from product_planner.policy_search import PolicySearch, index_documents

    def write_policy(file, policy_id, version, **metadata):
        lines = [f"{key} = {value}" for key, value in metadata.items()]
        source = "\n".join([
            "+++",
            f'policy_id = "{policy_id}"',
            f'version = "{version}"',
            *lines,
            "+++",
            "# 이용자 환불 정책",
            "",
            "## 환불 조건",
            "",
            "이용 시작 24시간 전까지 취소하면 전액 환불한다.",
        ])
        (tmp_path / file).write_text(source, encoding="utf-8")

    current = {
        "projects": '["reservations"]', "valid_from": "2025-01-01",
        "cancellation_actor": '"customer"',
    }
    write_policy("current.md", "REFUND-001", "1.0", **current)
    write_policy("expired.md", "REFUND-001", "0.8", **current, valid_until="2025-12-31")
    write_policy("retired.md", "REFUND-001", "0.9", **current, retired="true")
    write_policy("future.md", "REFUND-001", "2.0", **{**current, "valid_from": "2099-01-01"})
    write_policy("other.md", "PRIVATE-001", "1.0", **{**current, "projects": '["other"]'})

    async def embed_mock(**kwargs):
        return SimpleNamespace(embeddings=[[1.0, 0.0, 0.0] for _ in kwargs["input"]])

    model = Mock(embed=AsyncMock(side_effect=embed_mock))
    dsn = os.environ["PLANNER_TEST_DATABASE_URL"]
    schema = f"planner_test_{uuid4().hex}"
    async with await AsyncConnection.connect(dsn, autocommit=True) as admin:
        await admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            store = Store(make_conninfo(dsn, options=f"-c search_path={schema}"))
            await store.migrate()
            index = await index_documents(store, model, "test-embed:1", tmp_path)
            assert index["dimensions"] == 3
            assert index["documents"] == 5
            api = create_app(store, policy_project="reservations", embedding_model="test-embed:1")
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
                queued = await client.post("/runs", json={"request": "이용자 예약 취소 환불"})
            claim = await store.claim()
            assert str(claim.id) == queued.json()["id"]
            assert claim.policy_project == "reservations"
            assert claim.embedding_model == "test-embed:1"

            search = PolicySearch(store, model, "reservations", "test-embed:1")
            matches = (await search.search_policy("이용자 예약 취소 환불"))["results"]
            assert [(match["policy_id"], match["version"]) for match in matches] == [("REFUND-001", "1.0")]
            assert matches[0]["heading_path"] == ["이용자 환불 정책", "환불 조건"]
            assert matches[0]["start_line"] == 12
            source = await search.get_policy("REFUND-001", "1.0")
            rendered = render_markdown(PlannerResult.model_validate(DRAFT), [source])
            assert "current.md:L12" in rendered
            model.chat = AsyncMock(return_value=scoped_reply([SCOPED_REQUIREMENT]))
            await process(store, model, claim)
            run = await store.get(claim.id)
            assert run["status"] == "completed"
            assert run["outcome"]["evidence"][0]["source_path"] == "current.md"
            assert run["outcome"]["required_policies"] == [{"policy_id": "REFUND-001", "version": "1.0"}]
            assert model.chat.await_count == 1
            for identifier, version in [("REFUND-001", "0.8"), ("REFUND-001", "0.9"),
                                        ("REFUND-001", "2.0"), ("PRIVATE-001", "1.0")]:
                assert (await search.get_policy(identifier, version))["error"]["code"] == "policy_not_found"

            events = await store.events(claim.id)
            assert await search.can_replay(events, claim.request)
            second_model = Mock(embed=AsyncMock(side_effect=lambda **kwargs: SimpleNamespace(
                embeddings=[[1.0, 0.0] for _ in kwargs["input"]]
            )))
            await index_documents(store, second_model, "test-embed:2", tmp_path)
            assert (await search.search_policy("이용자 환불"))["results"] == matches
            write_policy("current.md", "REFUND-001", "1.0", **current, retired="true")
            await index_documents(store, model, "test-embed:1", tmp_path)
            assert not await search.can_replay(events, claim.request)
        finally:
            await admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
