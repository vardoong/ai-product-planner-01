import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest
from ollama import ChatResponse, Message

from product_planner.agent import RunSettings, run_agent
from product_planner.planner import PlannerResult, render_markdown
from product_planner.refund_timing import QUESTION


DRAFT = {
    "status": "draft",
    "prd": {
        "problem": "이용자가 환불 가능 시점을 알기 어렵다.",
        "goals": ["취소 전에 전액 환불 조건을 안내한다."],
        "non_goals": ["환불 정책 변경"],
        "requirements": [{"id": "R1", "description": "전액 환불 기준을 안내한다."}],
        "acceptance_criteria": [{
            "requirement_id": "R1",
            "criterion": "이용 시작 24시간 전에 취소 화면을 열면 전액 환불 문구가 표시된다.",
        }],
        "metrics": [{"name": "환불 문의율", "measurement_method": "환불 문의 수를 취소 건수로 나눈다."}],
    },
    "evidence": [{
        "claim": "전액 환불 조건",
        "policy_id": "REFUND-001",
        "version": "1.0",
        "location": "body",
        "quote": "이용 시작 24시간 전까지 취소하면 전액 환불한다.",
    }],
    "assumptions": [],
    "open_questions": ["환불 처리 기간은 얼마인가요?"],
}


def reply(content=""):
    return ChatResponse(message=Message(role="assistant", content=content))


def scoped_reply(*groups):
    data = {
        key: DRAFT["prd"][key] for key in ("problem", "goals", "non_goals", "metrics")
    }
    data.update(policy_requirements=list(groups), assumptions=[], open_questions=[])
    return reply(json.dumps(data))


SCOPED_REQUIREMENT = {
    "description": DRAFT["prd"]["requirements"][0]["description"],
    "acceptance_criterion": DRAFT["prd"]["acceptance_criteria"][0]["criterion"],
}


def read_policy():
    return ChatResponse(message=Message(
        role="assistant",
        tool_calls=[{"function": {
            "name": "get_policy",
            "arguments": {"policy_id": "REFUND-001", "version": "1.0"},
        }}],
    ))


def run_with(*replies, settings=RunSettings(), request="예약 취소 시 환불 안내를 개선해 줘."):
    client = Mock(chat=AsyncMock(side_effect=replies))
    run = asyncio.run(run_agent(client, request, settings, structured=True))
    return run, client


def test_structured_generation_uses_discovered_policy_and_returns_markdown():
    run, client = run_with(read_policy(), reply(), reply(json.dumps(DRAFT)))

    assert run.reason == "completed"
    assert run.model_calls == 3
    assert run.planner_result.status == "draft"
    output = render_markdown(run.planner_result)
    assert "[REFUND-001 v1.0, body]" in output
    assert QUESTION in output
    generation = client.chat.call_args.kwargs
    assert generation["format"] == PlannerResult.model_json_schema()
    assert "REFUND-001" in generation["messages"][0]["content"]
    assert "tools" not in generation


def test_missing_policy_returns_a_question_without_generating_a_draft():
    search = ChatResponse(message=Message(role="assistant", tool_calls=[{"function": {
        "name": "search_policy",
        "arguments": {"query": "주차장", "limit": 2},
    }}]))
    run, client = run_with(search, reply())

    assert run.reason == "needs_clarification"
    assert run.planner_result.prd is None
    assert run.planner_result.open_questions
    assert client.chat.await_count == 2


@pytest.mark.parametrize(("key", "value"), [
    ("policy_id", "FAKE-001"),
    ("version", "9.9"),
    ("quote", "환불은 하루 안에 처리한다."),
])
def test_invalid_citation_is_rejected_after_one_correction(key, value):
    invalid = deepcopy(DRAFT)
    invalid["evidence"][0][key] = value
    bad_response = reply(json.dumps(invalid))
    run, client = run_with(read_policy(), reply(), bad_response, bad_response)

    assert run.reason == "validation_error"
    assert run.planner_result is None
    assert len(run.validation_errors) == 2
    assert client.chat.await_count == 4
    assert "검증 오류" in client.chat.call_args.kwargs["messages"][-1]["content"]


def test_invalid_acceptance_link_can_be_corrected():
    invalid = deepcopy(DRAFT)
    invalid["prd"]["acceptance_criteria"][0]["requirement_id"] = "R9"
    run, _ = run_with(read_policy(), reply(), reply(json.dumps(invalid)), reply(json.dumps(DRAFT)))

    assert run.reason == "completed"
    assert run.model_calls == 4
    assert "수용 기준" in run.validation_errors[0]


def test_correction_respects_shared_model_budget():
    run, client = run_with(
        read_policy(), reply(), reply("{}"), settings=RunSettings(max_model_calls=3),
    )

    assert run.reason == "model_call_limit"
    assert run.planner_result is None
    assert run.validation_errors
    assert client.chat.await_count == 3


def test_unconfirmed_refund_timing_is_corrected_and_question_is_preserved():
    invalid = deepcopy(DRAFT)
    invalid["prd"]["requirements"][0]["description"] = "환불 처리 기간을 1~3일로 안내한다."
    corrected = deepcopy(DRAFT)
    corrected["open_questions"] = ["어느 화면에 안내하나요?", "환불 처리 기간이 1~3일인가요?"]
    request = "환불 조건을 안내하고 환불 처리 기간을 넣을지도 확인해 줘."

    run, client = run_with(
        read_policy(), reply(), reply(json.dumps(invalid)), reply(json.dumps(corrected)), request=request
    )

    assert run.request == request
    assert run.reason == "completed"
    assert run.planner_result.open_questions == ["어느 화면에 안내하나요?", QUESTION]
    assert len(run.validation_errors) == 1
    assert "환불 처리 기간" in run.validation_errors[0]
    first_draft_prompt = client.chat.call_args_list[2].kwargs["messages"][0]["content"]
    assert "환불 조건을 안내해 주세요." in first_draft_prompt
    assert "넣을지도 확인해 줘" not in first_draft_prompt
    correction = client.chat.call_args.kwargs["messages"]
    assert [message["role"] for message in correction] == ["user"]
    assert "prd.requirements" in correction[0]["content"]
    assert "1~3일" not in correction[0]["content"]


def test_unconfirmed_timing_cannot_be_returned_after_failed_correction():
    invalid = deepcopy(DRAFT)
    invalid["assumptions"] = ["환불 처리 기간은 1~3일이다."]
    bad_response = reply(json.dumps(invalid))
    run, _ = run_with(read_policy(), reply(), bad_response, bad_response)

    assert run.reason == "validation_error"
    assert run.planner_result is None
    assert len(run.validation_errors) == 2


def test_documented_refund_timing_can_be_cited():
    sample = deepcopy(DRAFT)
    sample["prd"]["requirements"][0]["description"] = "환불 처리 기간은 3영업일로 안내한다."
    body = "## 환불 처리 기간\n3영업일 이내에 결제 금액을 반환한다."
    sample["evidence"][0]["quote"] = body
    result = PlannerResult.model_validate(sample)

    result.validate_evidence([{"policy_id": "REFUND-001", "version": "1.0", "body": body}])


@pytest.mark.parametrize("description", [
    "이용 당일 취소 시 환불 불가를 표시한다.",
    "이용 시작 24시간 전까지 취소하면 전액 환불 처리된다.",
    "전액 환불 처리 후 안내 문구가 3초 이내에 표시된다.",
])
def test_cancellation_cutoff_does_not_become_refund_processing_time(description):
    sample = deepcopy(DRAFT)
    sample["prd"]["requirements"][0]["description"] = description
    result = PlannerResult.model_validate(sample)
    result.validate_evidence([{
        "policy_id": "REFUND-001", "version": "1.0", "body": sample["evidence"][0]["quote"],
    }])


def test_approval_rejects_legacy_draft_with_unconfirmed_timing():
    from product_planner.approvals import ReviewConflict, delivery_payload

    sample = deepcopy(DRAFT)
    sample["prd"]["metrics"][0]["name"] = "환불 처리 소요 시간"
    evidence = [{"policy_id": "REFUND-001", "version": "1.0", "body": sample["evidence"][0]["quote"]}]
    with pytest.raises(ReviewConflict, match="invalid_draft"):
        delivery_payload(sample, evidence)
