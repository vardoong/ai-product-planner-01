import argparse
import asyncio
import logging
import os
from collections.abc import Awaitable, Callable

from ollama import AsyncClient
from psycopg import Error as DatabaseError

from .agent import RunResult, RunSettings, run_agent
from .approvals import ReviewSettings, Reviews
from .planner import SUPPORTED_PROMPT_VERSIONS
from .policy_search import PolicySearch
from .store import Claim, LeaseLost, Store

LOGGER = logging.getLogger(__name__)
DEFAULT_DSN = "postgresql://planner:planner@127.0.0.1:55432/planner"


def local_store() -> Store:
    return Store(os.environ.get("PLANNER_DATABASE_URL", DEFAULT_DSN))


class Journal:
    def __init__(self, store: Store, claim: Claim, events: list[dict]):
        self.store = store
        self.claim = claim
        self.events = events
        self.seq = 0

    async def checkpoint(self, kind: str, invoke: Callable[[], Awaitable[dict]]) -> dict:
        self.seq += 1
        if self.seq <= len(self.events):
            event = self.events[self.seq - 1]
            if event["seq"] != self.seq or event["kind"] != kind:
                raise ValueError("checkpoint sequence mismatch")
            return event["payload"]

        payload = await invoke()
        await self.store.append(self.claim, self.seq, kind, payload)
        return payload


async def process(store: Store, client: AsyncClient, claim: Claim) -> None:
    settings = RunSettings(model=claim.model, prompt_version=claim.prompt_version)
    events = await store.events(claim.id)
    if claim.prompt_version not in SUPPORTED_PROMPT_VERSIONS:
        run = RunResult(claim.request, settings, reason="prompt_version_unavailable")
        await store.finish(claim, run)
        return

    journal = Journal(store, claim, events)
    policy = (
        PolicySearch(store, client, claim.policy_project, claim.embedding_model)
        if claim.policy_project and claim.embedding_model else None
    )
    if policy is not None and not await policy.can_replay(events, claim.request):
        run = RunResult(claim.request, settings, reason="policy_evidence_changed")
    else:
        run = await run_agent(
            client, claim.request, settings, structured=True, checkpoint=journal.checkpoint,
            policy_backend=policy,
        )
    await store.finish(claim, run)


async def serve(store: Store, once: bool) -> None:
    await store.migrate()
    client = AsyncClient(host="http://127.0.0.1:11434", timeout=90.0)
    reviews = Reviews(store, ReviewSettings.from_env())
    while True:
        try:
            if await reviews.execute_next():
                if once:
                    return
                continue
            claim = await store.claim()
            if claim is not None:
                await process(store, client, claim)
        except LeaseLost:
            LOGGER.warning("worker_lease_lost")
        except DatabaseError:
            LOGGER.warning("worker_database_unavailable")
            if once:
                raise SystemExit(1) from None
            await asyncio.sleep(1)
            continue

        if once:
            return
        if claim is None:
            await asyncio.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="대기 중인 기획 작업을 실행합니다.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="대기 작업 한 건을 처리합니다.")
    mode.add_argument("--migrate", action="store_true", help="DB 스키마 마이그레이션을 적용합니다.")
    args = parser.parse_args()
    store = local_store()
    try:
        asyncio.run(store.migrate() if args.migrate else serve(store, args.once))
    except DatabaseError:
        LOGGER.error("worker_database_unavailable")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
