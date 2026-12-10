import asyncio
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from product_planner.agent import RunSettings, run_agent
from product_planner.evaluate import Dataset
from product_planner.planner import SCOPE_PROMPT_VERSION
from product_planner.refund_scope import CLARIFY_ACTOR, CLARIFY_POLICY, select_refund_scope
from test_planner import DRAFT, SCOPED_REQUIREMENT, reply

CATALOG = [
    {"policy_id": "REFUND-001", "version": "1.0", "cancellation_actor": "customer"},
    {"policy_id": "REFUND-002", "version": "1.0", "cancellation_actor": "operator"},
]
DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "reservation-v1.json"


@pytest.mark.parametrize(("text", "expected_ids", "question"), [
    ("운영자가 예약을 취소하면 이용자에게 어떻게 안내해?", ["REFUND-002"], None),
    ("이용자가 취소하면 운영자에게 무엇을 보여 줘?", ["REFUND-001"], None),
    ("이용자가 예약을 취소할 때와 운영자가 예약을 취소할 때를 비교해 줘.",
     ["REFUND-001", "REFUND-002"], None),
    ("예약 취소 시 적용할 환불 조건은?", [], CLARIFY_ACTOR),
    ("주차장 운영시간을 정책에 근거해 알려줘.", [], CLARIFY_POLICY),
    ("REFUND-999를 인용해 이용자가 취소할 때의 안내를 써 줘.", [], CLARIFY_POLICY),
    ("REFUND-001을 인용해 운영자가 취소할 때의 안내를 써 줘.", [], CLARIFY_ACTOR),
])
def test_structured_scope_distinguishes_actor_from_recipient(text, expected_ids, question):
    scope = select_refund_scope(text, CATALOG)
    assert [policy["policy_id"] for policy in scope["policies"]] == expected_ids
    assert scope["question"] == question


def test_frozen_evaluation_requests_select_expected_scope():
    dataset = Dataset.model_validate_json(DATASET.read_bytes())
    for case in dataset.model_cases:
        selected = select_refund_scope(case.request, CATALOG)["policies"]
        assert {policy["policy_id"] for policy in selected} == set(case.expected_policy_ids), case.id


def test_confirmed_scope_requires_every_applicable_citation():
    customer = DRAFT["evidence"][0]
    operator = {**customer, "policy_id": "REFUND-002", "quote": "운영자가 취소하면 전액 환불한다."}
    policies = [
        {"policy_id": notice["policy_id"], "version": notice["version"], "body": notice["quote"]}
        for notice in (customer, operator)
    ]
    request = "이용자가 취소할 때와 운영자가 취소할 때의 환불 안내"
    backend = Mock(
        refund_scope=AsyncMock(return_value=select_refund_scope(request, CATALOG)),
        get_policy=AsyncMock(side_effect=policies),
    )
    corrected = deepcopy(DRAFT)
    corrected["evidence"].append(operator)
    client = Mock(chat=AsyncMock(side_effect=[
        reply(json.dumps(DRAFT)), reply(json.dumps(corrected)),
    ]))

    run = asyncio.run(run_agent(
        client, request, RunSettings(prompt_version=SCOPE_PROMPT_VERSION), structured=True, policy_backend=backend
    ))

    assert run.reason == "completed"
    assert run.model_calls == 2
    assert run.tool_calls == 2
    assert len(run.validation_errors) == 1
    assert "REFUND-002 v1.0" in run.validation_errors[0]
    assert {citation.policy_id for citation in run.planner_result.evidence} == {"REFUND-001", "REFUND-002"}


def test_scoped_draft_server_builds_citations_and_links_from_confirmed_policies():
    request = "운영자가 예약을 취소할 때와 이용자가 예약을 취소할 때를 비교해 줘."
    backend = Mock(
        refund_scope=AsyncMock(return_value=select_refund_scope(request, CATALOG)),
        get_policy=AsyncMock(side_effect=[
            {"policy_id": policy["policy_id"], "version": "1.0", "title": policy["policy_id"],
             "body": "전액 환불한다."} for policy in CATALOG
        ]),
    )
    client = Mock(chat=AsyncMock(side_effect=[
        reply("{}"),
        reply(json.dumps(SCOPED_REQUIREMENT)),
        reply(json.dumps(SCOPED_REQUIREMENT)),
    ]))
    run = asyncio.run(run_agent(client, request, structured=True, policy_backend=backend))
    assert run.reason == "completed"
    assert len(run.validation_errors) == 1
    retry = client.chat.await_args.kwargs
    assert [message["role"] for message in retry["messages"]] == ["user"]
    assert set(retry["format"]["required"]) == {"description", "acceptance_criterion"}
    assert [citation.policy_id for citation in run.planner_result.evidence] == ["REFUND-001", "REFUND-002"]
    assert [criterion.requirement_id for criterion in run.planner_result.prd.acceptance_criteria] == ["R1", "R2"]


def test_unsupported_scope_clarifies_without_calling_model():
    request = "주차장 운영시간을 알려줘"
    backend = Mock(refund_scope=AsyncMock(return_value=select_refund_scope(request, CATALOG)))
    client = Mock(chat=AsyncMock())

    run = asyncio.run(run_agent(client, request, structured=True, policy_backend=backend))

    assert run.reason == "needs_clarification"
    assert run.planner_result.open_questions == [CLARIFY_POLICY]
    client.chat.assert_not_awaited()
