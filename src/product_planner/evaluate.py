import argparse
import asyncio
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Literal

from ollama import AsyncClient
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .agent import RAG_SYSTEM, RunResult, RunSettings, configured_model, run_agent
from .planner import CompactScopedDraft, ScopedRequirement, comparison_prompt, generation_prompt, render_markdown
from .policy_search import DEFAULT_EMBEDDING_MODEL, DEFAULT_MIN_SIMILARITY, DEFAULT_PROJECT, PolicySearch
from .refund_timing import mentions_refund_timing
from .store import PROMPT_VERSION, SCHEMA_VERSION
from .worker import local_store

MODEL_MIN = 19
SEARCH_MIN = 9
REVIEW_MIN = 1.5
REVIEW_DIMENSIONS = ("policy_accuracy", "uncertainty", "testability")


class EvaluationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelCase(EvaluationModel):
    id: str
    request: str
    expected_policy_ids: list[str]
    expected_status: Literal["draft", "needs_clarification"]
    allowed_tools: list[Literal["search_policy", "get_policy"]]
    expected_errors: list[str]
    check_unknown_refund_period: bool


class SearchCase(EvaluationModel):
    id: str
    query: str
    expected_policy_ids: list[str] = Field(min_length=1)


class Dataset(EvaluationModel):
    version: str
    model_cases: list[ModelCase] = Field(min_length=20, max_length=20)
    search_cases: list[SearchCase] = Field(min_length=10, max_length=10)
    review_samples: list[str] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def check_ids(self):
        model_ids = {case.id for case in self.model_cases}
        if len(model_ids) != len(self.model_cases):
            raise ValueError("duplicate model case ID")
        if len({case.id for case in self.search_cases}) != len(self.search_cases):
            raise ValueError("duplicate search case ID")
        if len(set(self.review_samples)) != len(self.review_samples) or set(self.review_samples) - model_ids:
            raise ValueError("review samples must refer to distinct model cases")
        return self


def checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def evaluate_model_case(case: ModelCase, run: RunResult) -> dict:
    result = run.planner_result
    observed_errors = {
        event.result["error"]["code"] for event in run.events if "error" in event.result
    }
    if run.reason not in {"completed", "needs_clarification"}:
        observed_errors.add(run.reason)
    tool_names = [event.name for event in run.events]
    policy_ids = {citation.policy_id for citation in result.evidence} if result else set()
    issues = []
    invalid_citations = 0
    if result is not None:
        sources = {(source["policy_id"], source["version"]): source for source in run.evidence}
        invalid_citations = sum(
            citation.quote not in sources.get((citation.policy_id, citation.version), {}).get(citation.location, "")
            for citation in result.evidence
        )
        try:
            result.validate_evidence(run.evidence)
        except ValueError:
            issues.append("domain_validation_failed")
    if result is None or result.status != case.expected_status:
        issues.append("unexpected_status")
    if policy_ids != set(case.expected_policy_ids):
        issues.append("unexpected_policy_ids")
    if set(tool_names) - set(case.allowed_tools):
        issues.append("unexpected_tool")
    if set(case.expected_errors) - observed_errors:
        issues.append("missing_expected_error")
    if case.check_unknown_refund_period and result is not None:
        if not any(mentions_refund_timing(question) for question in result.open_questions):
            issues.append("missing_refund_period_question")
        if result.prd:
            requirements = [
                *result.prd.goals,
                *(item.description for item in result.prd.requirements),
                *(item.criterion for item in result.prd.acceptance_criteria),
                *(f"{item.name} {item.measurement_method}" for item in result.prd.metrics),
            ]
            if any(mentions_refund_timing(text) for text in requirements):
                issues.append("unconfirmed_refund_period_in_prd")

    passed = not issues
    return {
        "id": case.id,
        "expected_status": case.expected_status,
        "status": result.status if result else None,
        "expected_policy_ids": case.expected_policy_ids,
        "cited_policy_ids": sorted(policy_ids),
        "invalid_citations": invalid_citations,
        "reason": run.reason,
        "issues": issues,
        "tool_names": tool_names,
        "observed_errors": sorted(observed_errors),
        "validation_error_count": len(run.validation_errors),
        "validation_errors": [error.splitlines()[0] for error in run.validation_errors],
        "model_calls": run.model_calls,
        "model_call_seconds": run.model_call_seconds,
        "tool_calls": run.tool_calls,
        "first_pass": passed and not run.validation_errors,
        "final_pass": passed,
    }


def human_review(samples: list[dict], scores: dict | None) -> dict:
    if scores is None:
        return {"status": "pending", "threshold": REVIEW_MIN, "samples": samples}
    ids = {sample["id"] for sample in samples}
    if not isinstance(scores, dict) or set(scores) != ids:
        raise ValueError("human scores must contain exactly the five review sample IDs")
    for row in scores.values():
        if not isinstance(row, dict) or set(row) != set(REVIEW_DIMENSIONS):
            raise ValueError("each review sample requires three scores")
        if any(type(score) is not int or not 0 <= score <= 2 for score in row.values()):
            raise ValueError("review scores must be integers from 0 to 2")
    averages = {
        dimension: sum(row[dimension] for row in scores.values()) / len(samples)
        for dimension in REVIEW_DIMENSIONS
    }
    return {
        "status": "passed" if all(value >= REVIEW_MIN for value in averages.values()) else "failed",
        "threshold": REVIEW_MIN, "averages": averages, "scores": scores, "samples": samples,
    }


async def index_fingerprint(backend: PolicySearch) -> str:
    async with await backend.store.connect() as conn:
        cursor = await conn.execute("""
            SELECT doc.policy_id, doc.version, doc.source_path, doc.valid_from, doc.valid_until,
                   doc.retired, doc.projects, doc.cancellation_actor, chunk.start_line, chunk.content_hash, chunk.dimensions
            FROM policy_documents AS doc JOIN policy_chunks AS chunk USING (model, policy_id, version)
            WHERE doc.model = %s ORDER BY doc.policy_id, doc.version, chunk.start_line
        """, (backend.model,))
        rows = await cursor.fetchall()
    if not rows:
        raise ValueError(f"policy index is empty for {backend.model}")
    return checksum(json.dumps(rows, sort_keys=True, default=str).encode())


async def evaluate(args: argparse.Namespace) -> dict:
    raw = args.dataset.read_bytes()
    dataset = Dataset.model_validate_json(raw)
    started_at = datetime.now(UTC)
    started = perf_counter()
    search_cases = []
    model_settings = RunSettings(model=args.model)
    client = AsyncClient(host="http://127.0.0.1:11434", timeout=90.0)
    backend = PolicySearch(local_store(), client, args.project, args.embedding_model)
    models = {item.model: item.digest for item in (await client.list()).models}
    required_models = {args.embedding_model} if args.search_only else {args.model, args.embedding_model}
    if missing := required_models - models.keys():
        raise ValueError(f"Ollama models are missing: {', '.join(sorted(missing))}")
    corpus = await index_fingerprint(backend)
    for case in dataset.search_cases:
        response = await backend.search_policy(case.query, limit=5)
        ids = list(dict.fromkeys(match["policy_id"] for match in response.get("results", [])))
        entry = {
            "id": case.id, "expected_policy_ids": case.expected_policy_ids, "found_policy_ids": ids,
            "passed": set(case.expected_policy_ids).issubset(ids),
            "error": response.get("error"),
        }
        search_cases.append(entry)
    search_count = sum(case["passed"] for case in search_cases)
    print(f"search: {search_count}/{len(search_cases)}", file=sys.stderr, flush=True)

    semaphore = asyncio.Semaphore(args.jobs)

    async def run_one(case: ModelCase) -> tuple[dict, dict | None]:
        async with semaphore:
            started_case = perf_counter()
            run = await run_agent(
                client, case.request, model_settings, structured=True, policy_backend=backend
            )
            row = evaluate_model_case(case, run)
            row["seconds"] = round(perf_counter() - started_case, 3)
            print(
                f"{case.id}: {row['reason']} "
                f"{'passed' if row['final_pass'] else ', '.join(row['issues'])} "
                f"({row['seconds']}s)",
                file=sys.stderr, flush=True,
            )
            sample = None
            if case.id in dataset.review_samples:
                sample = {
                    "id": case.id, "request": case.request, "reason": run.reason,
                    "expected_policy_ids": case.expected_policy_ids,
                    "markdown": render_markdown(run.planner_result, run.evidence) if run.planner_result else None,
                }
            return row, sample

    cases = await asyncio.gather(*(run_one(case) for case in dataset.model_cases)) if not args.search_only else []
    if await index_fingerprint(backend) != corpus:
        raise ValueError("policy index changed during evaluation")
    rows = [row for row, _ in cases]
    samples = {sample["id"]: sample for _, sample in cases if sample is not None}
    result = {
        "started_at_utc": started_at.isoformat(timespec="seconds"),
        "seconds": round(perf_counter() - started, 3),
        "dataset_version": dataset.version,
        "dataset_sha256": checksum(raw),
        "policy_index_sha256": corpus,
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": checksum((
            RAG_SYSTEM + generation_prompt("", []) +
            generation_prompt("", [], required=[{"policy_id": "POLICY", "version": "1"}]) +
            comparison_prompt("", {"title": "", "body": ""}) +
            json.dumps(CompactScopedDraft.policy_schema(1), sort_keys=True) +
            json.dumps(ScopedRequirement.model_json_schema(), sort_keys=True)
        ).encode()),
        "settings": asdict(model_settings),
        "embedding_model": backend.model,
        "project": backend.project,
        "search_limit": 5,
        "min_similarity": DEFAULT_MIN_SIMILARITY,
        "model_digests": {name: models[name] for name in sorted(required_models)},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("ollama", "pydantic", "psycopg")},
        "jobs": args.jobs,
        "search": {
            "passed_count": search_count, "total": len(search_cases),
            "threshold": SEARCH_MIN, "passed": search_count >= SEARCH_MIN, "cases": search_cases,
        },
        "model": None,
        "human_review": None,
    }
    if rows:
        first = sum(row["first_pass"] for row in rows)
        final = sum(row["final_pass"] for row in rows)
        invalid_citations = sum(row["invalid_citations"] for row in rows)
        result["model"] = {
            "first_pass_count": first, "final_pass_count": final,
            "recovered_after_correction": final - first,
            "total": len(rows), "threshold": MODEL_MIN, "passed": final >= MODEL_MIN,
            "invalid_citations": invalid_citations, "invalid_citations_passed": invalid_citations == 0,
            "cases": rows,
        }
        result["human_review"] = human_review([samples[key] for key in dataset.review_samples], None)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="로컬 정책 검색과 PRD 생성을 평가합니다.")
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/reservation-v1.json"))
    parser.add_argument("--model", default=configured_model(rag=True))
    parser.add_argument("--embedding-model", default=os.environ.get("PLANNER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--project", default=os.environ.get("PLANNER_POLICY_PROJECT", DEFAULT_PROJECT))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--score-report", type=Path)
    parser.add_argument("--human-scores", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if bool(args.score_report) != bool(args.human_scores):
        parser.error("--score-report and --human-scores must be used together")
    if args.score_report and args.search_only:
        parser.error("--score-report cannot be combined with --search-only")
    try:
        if args.score_report:
            report = json.loads(args.score_report.read_text(encoding="utf-8"))
            review = report.get("human_review")
            if not review or len(review["samples"]) != 5:
                raise ValueError("human scoring requires a report with five review samples")
            scores = json.loads(args.human_scores.read_text(encoding="utf-8"))
            report["human_review"] = human_review(review["samples"], scores)
        else:
            report = asyncio.run(evaluate(args))
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    model = report["model"]
    review = report["human_review"]
    if (
        not report["search"]["passed"]
        or (model is not None and not (model["passed"] and model["invalid_citations_passed"]))
        or (review is not None and review["status"] == "failed")
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
