import hashlib

import pytest

from product_planner.policy_documents import parse_document

METADATA = """+++
policy_id = "REFUND-001"
version = "1.0"
projects = ["reservations"]
valid_from = 2025-01-01
+++
"""


def test_sections_preserve_headings_lines_and_content_hash():
    policy = parse_document(
        METADATA + "# 예약 정책\n\n## 환불 조건\n\n전액 환불\n\n"
        "### 예외\n\n```md\n# 코드 안의 제목\n```\n", "refund.md"
    )
    first, second = policy.chunks
    assert first.headings == ("예약 정책", "환불 조건")
    assert (first.start_line, first.end_line) == (11, 11)
    assert first.content_hash == hashlib.sha256("전액 환불".encode()).hexdigest()
    assert second.headings == ("예약 정책", "환불 조건", "예외")
    assert "# 코드 안의 제목" in second.content


def test_invalid_effective_period_is_rejected():
    with pytest.raises(ValueError, match="valid_until"):
        parse_document(
            METADATA.replace("valid_from = 2025-01-01", "valid_from = 2025-01-01\nvalid_until = 2024-01-01")
            + "# 정책\n본문\n",
            "refund.md",
        )
