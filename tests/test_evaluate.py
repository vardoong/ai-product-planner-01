from copy import deepcopy
from pathlib import Path

import pytest

from product_planner.agent import RunResult, RunSettings, ToolEvent
from product_planner.evaluate import Dataset, evaluate_model_case, human_review
from product_planner.planner import PlannerResult
from test_planner import DRAFT

DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "reservation-v1.json"


def load_cases():
    dataset = Dataset.model_validate_json(DATASET.read_bytes())
    return {case.id: case for case in dataset.model_cases}


def run_for(draft):
    return RunResult(
        "환불 정책", RunSettings(), reason="completed",
        evidence=[{"policy_id": "REFUND-001", "version": "1.0", "body": DRAFT["evidence"][0]["quote"]}],
        planner_result=PlannerResult.model_validate(draft),
    )


def test_dataset_and_first_attempt_and_correction():
    cases = load_cases()
    assert len(cases) == 20
    run = run_for(DRAFT)
    row = evaluate_model_case(cases["customer-cutoff"], run)
    assert row["first_pass"] and row["final_pass"]
    run.validation_errors.append("invalid JSON")
    recovered = evaluate_model_case(cases["customer-cutoff"], run)
    assert not recovered["first_pass"] and recovered["final_pass"]


def test_refund_period_in_requirements_fails_domain_validation_and_evaluation():
    sample = deepcopy(DRAFT)
    sample["prd"]["requirements"][0]["description"] = "환불 처리 기간을 [수치]일로 표시한다."
    run = run_for(sample)
    with pytest.raises(ValueError, match="환불 처리 기간"):
        run.planner_result.validate_evidence(run.evidence)
    row = evaluate_model_case(load_cases()["customer-unknown-period"], run)
    assert not row["final_pass"]
    assert row["issues"] == ["domain_validation_failed", "unconfirmed_refund_period_in_prd"]


def test_wrong_policy_and_unapproved_tool_fail_evaluation():
    run = run_for(DRAFT)
    run.events.append(ToolEvent("write_policy", {"error": {"code": "tool_not_allowed"}}))
    row = evaluate_model_case(load_cases()["operator-full"], run)
    assert set(row["issues"]) == {"unexpected_policy_ids", "unexpected_tool"}


def test_review_scores_require_all_five_samples():
    samples = [{"id": str(i)} for i in range(5)]
    scores = {sample["id"]: {"policy_accuracy": 2, "uncertainty": 1, "testability": 2} for sample in samples}
    assert human_review(samples, None)["status"] == "pending"
    assert human_review(samples, scores)["status"] == "failed"
    for score in scores.values():
        score["uncertainty"] = 2
    assert human_review(samples, scores)["status"] == "passed"
    with pytest.raises(ValueError, match="sample IDs"):
        human_review(samples, {})
