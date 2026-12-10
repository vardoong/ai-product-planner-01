import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict

from ollama import AsyncClient

from .agent import RunSettings, configured_model, run_agent
from .planner import render_markdown
from .policy_search import DEFAULT_EMBEDDING_MODEL, DEFAULT_PROJECT, PolicySearch
from .worker import local_store


def main() -> None:
    parser = argparse.ArgumentParser(description="가상 예약 정책에 근거해 답변합니다.")
    parser.add_argument("request")
    parser.add_argument("--trace", action="store_true", help="도구 결과를 표준 오류에 표시합니다.")
    parser.add_argument("--json", action="store_true", help="종료 이유와 근거를 JSON으로 출력합니다.")
    parser.add_argument("--answer", action="store_true", help="정책 질의에 일반 답변을 출력합니다.")
    parser.add_argument("--rag", action="store_true", help="색인된 Markdown 정책을 검색합니다.")
    args = parser.parse_args()
    client = AsyncClient(host="http://127.0.0.1:11434", timeout=90.0)
    policy = PolicySearch(
        local_store(), client,
        os.environ.get("PLANNER_POLICY_PROJECT", DEFAULT_PROJECT),
        os.environ.get("PLANNER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    ) if args.rag else None
    run = asyncio.run(run_agent(
        client, args.request, RunSettings(model=configured_model(rag=args.rag)),
        structured=not args.answer, policy_backend=policy,
    ))

    if args.trace:
        for event in run.events:
            print(f"{event.name} {json.dumps(event.result, ensure_ascii=False)}", file=sys.stderr)

    succeeded = run.reason in {"completed", "needs_clarification"}
    if args.json or not succeeded:
        payload = asdict(run)
        if run.planner_result is not None:
            payload["planner_result"] = run.planner_result.model_dump(mode="json")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif run.planner_result is not None:
        print(render_markdown(run.planner_result, run.evidence))
    else:
        print(run.answer)

    if not succeeded:
        sys.exit(1)


if __name__ == "__main__":
    main()
