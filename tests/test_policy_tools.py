import pytest

from product_planner.policy_tools import execute_tool


def test_operator_refund_policy_is_ranked_first_and_read_by_version():
    result = execute_tool("search_policy", {"query": "운영자 예약 취소 환불", "limit": 2})
    match = result["results"][0]
    assert match["policy_id"] == "REFUND-002"
    assert "body" not in match
    policy = execute_tool("get_policy", {"policy_id": match["policy_id"], "version": match["version"]})
    assert "전액 환불" in policy["body"]


def test_unknown_tool_is_rejected():
    assert execute_tool("write_policy", {}) == {
        "error": {"code": "tool_not_allowed", "retryable": False}
    }


@pytest.mark.parametrize("arguments", [
    {"query": "환불", "limit": "2"},
    {"query": "환불", "limit": 0},
    {"query": " ", "limit": 2},
    {"query": "환불", "limit": 2, "project": "external"},
])
def test_invalid_arguments_are_rejected(arguments):
    assert execute_tool("search_policy", arguments) == {
        "error": {"code": "invalid_arguments", "retryable": True}
    }


def test_search_can_return_no_results():
    assert execute_tool("search_policy", {"query": "주차장", "limit": 2}) == {"results": []}


def test_unknown_policy_version_is_rejected():
    assert execute_tool("get_policy", {"policy_id": "REFUND-001", "version": "2.0"}) == {
        "error": {"code": "policy_not_found", "retryable": False}
    }
