import asyncio
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from ollama import ChatResponse, Message

from product_planner.agent import RunSettings, run_agent
from product_planner.policy_tools import REGISTRY


def tool(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


SEARCH = tool("search_policy", query="이용자 예약 취소", limit=1)
READ = tool("get_policy", policy_id="REFUND-001", version="1.0")
FINAL = ChatResponse(message=Message(role="assistant", content="[REFUND-001 v1.0]"))


def calls(*tools):
    return ChatResponse(message=Message(role="assistant", tool_calls=list(tools)))


def test_agent_preserves_tool_order_and_returns_evidence():
    assistant = calls(SEARCH, READ)
    client = Mock(chat=AsyncMock(side_effect=[assistant, FINAL]))

    run = asyncio.run(run_agent(client, "이용자 환불 조건"))

    assert run.reason == "completed"
    assert run.answer == "[REFUND-001 v1.0]"
    assert (run.model_calls, run.tool_calls) == (2, 2)
    assert "전액 환불" in run.evidence[0]["body"]
    messages = client.chat.call_args.kwargs["messages"]
    assert messages[-3] == assistant.message
    assert [message["role"] for message in messages[-2:]] == ["tool", "tool"]
    assert [message["tool_name"] for message in messages[-2:]] == ["search_policy", "get_policy"]


def test_repeat_uses_normalized_cache_and_stops_without_progress(monkeypatch):
    schema, handler = REGISTRY["get_policy"]
    read = Mock(wraps=handler)
    monkeypatch.setitem(REGISTRY, "get_policy", (schema, read))
    padded_read = tool("get_policy", version=" 1.0 ", policy_id=" REFUND-001 ")
    client = Mock(chat=AsyncMock(side_effect=[calls(READ), calls(padded_read), calls(READ)]))

    run = asyncio.run(run_agent(client, "환불 조건"))

    assert run.reason == "no_progress"
    assert run.tool_calls == 3
    read.assert_called_once_with(policy_id="REFUND-001", version="1.0")
    assert len(run.evidence) == 1


def test_tool_limit_retains_evidence_and_does_not_execute_extra_calls():
    client = Mock(chat=AsyncMock(return_value=calls(READ, SEARCH)))
    run = asyncio.run(run_agent(client, "환불 조건", RunSettings(max_tool_calls=1)))

    assert run.reason == "tool_call_limit"
    assert run.tool_calls == 1
    assert [event.name for event in run.events] == ["get_policy"]
    assert run.evidence[0]["policy_id"] == "REFUND-001"


def test_model_limit_retains_evidence():
    client = Mock(chat=AsyncMock(return_value=calls(READ)))
    run = asyncio.run(run_agent(client, "환불 조건", RunSettings(max_model_calls=1)))

    assert run.reason == "model_call_limit"
    assert client.chat.await_count == 1
    assert run.evidence[0]["policy_id"] == "REFUND-001"


def test_deadline_cancels_in_flight_call_and_retains_evidence():
    async def chat(**kwargs):
        if len(kwargs["messages"]) == 2:
            return calls(READ)
        await asyncio.Event().wait()

    client = Mock(chat=AsyncMock(side_effect=chat))
    run = asyncio.run(run_agent(client, "환불 조건", RunSettings(timeout_seconds=0.05)))

    assert run.reason == "run_timeout"
    assert run.model_calls == 2
    assert run.evidence[0]["policy_id"] == "REFUND-001"


def test_permission_error_is_recorded_and_missing_evidence_prompts_for_clarification():
    client = Mock(chat=AsyncMock(side_effect=[calls(tool("write_policy")), FINAL]))
    run = asyncio.run(run_agent(client, "환불 조건"))

    assert run.reason == "needs_clarification"
    assert "확인" in run.answer
    assert run.events[0].result["error"]["code"] == "tool_not_allowed"
    assert run.evidence == []


@pytest.mark.parametrize(("error", "reason"), [
    (httpx.ReadTimeout("model timed out"), "model_timeout"),
    (ConnectionError("server unavailable"), "model_connection_error"),
])
def test_model_failure_exposes_reason(error, reason):
    client = Mock(chat=AsyncMock(side_effect=error))
    run = asyncio.run(run_agent(client, "환불 조건"))

    assert run.reason == reason
    assert run.model_calls == 1
