import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .refund_timing import (
    QUESTION,
    UnconfirmedRefundTiming,
    confirmed_refund_request,
    mentions_refund_timing,
    policy_has_refund_timing,
    specifies_refund_timing,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
LEGACY_PROMPT_VERSION = "1"
REFUND_TIMING_PROMPT_VERSION = "2"
SCOPE_PROMPT_VERSION = "3"
SCOPED_DRAFT_PROMPT_VERSION = "4"
CONCISE_SCOPED_PROMPT_VERSION = "5"
COMPACT_PROMPT_VERSION = "6"
PROMPT_VERSION = "7"
COMPACT_PROMPT_VERSIONS = {COMPACT_PROMPT_VERSION, PROMPT_VERSION}
SCOPED_DRAFT_VERSIONS = {
    SCOPED_DRAFT_PROMPT_VERSION, CONCISE_SCOPED_PROMPT_VERSION, *COMPACT_PROMPT_VERSIONS,
}
SUPPORTED_PROMPT_VERSIONS = {
    LEGACY_PROMPT_VERSION, REFUND_TIMING_PROMPT_VERSION, SCOPE_PROMPT_VERSION, *SCOPED_DRAFT_VERSIONS,
}


class PlannerModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Requirement(PlannerModel):
    id: Text
    description: Text


class AcceptanceCriterion(PlannerModel):
    requirement_id: Text
    criterion: Text


class Metric(PlannerModel):
    name: Text
    measurement_method: Text
    baseline: Text | None = None
    provisional_target: Text | None = None


class PRD(PlannerModel):
    problem: Text
    goals: list[Text] = Field(min_length=1)
    non_goals: list[Text]
    requirements: list[Requirement] = Field(min_length=1)
    acceptance_criteria: list[AcceptanceCriterion] = Field(min_length=1)
    metrics: list[Metric] = Field(min_length=1)


class Citation(PlannerModel):
    claim: Text
    policy_id: Text
    version: Text
    location: Literal["excerpt", "body"]
    quote: Text


class PlannerResult(PlannerModel):
    status: Literal["draft", "needs_clarification"]
    prd: PRD | None
    evidence: list[Citation]
    assumptions: list[Text]
    open_questions: list[Text]

    def validate_evidence(self, policies: list[dict]) -> None:
        sources = {(policy["policy_id"], policy["version"]): policy for policy in policies}
        for citation in self.evidence:
            source = sources.get((citation.policy_id, citation.version), {})
            if citation.quote not in source.get(citation.location, ""):
                raise ValueError(
                    f"인용의 정책 ID, 버전, 위치, 발췌문을 확인하세요. "
                    f"({citation.policy_id} v{citation.version}, {citation.location})"
                )

        self.validate_refund_timing()

        if self.status == "needs_clarification":
            if self.prd is not None or not self.open_questions:
                raise ValueError("needs_clarification은 prd가 null이며 확인 질문이 있어야 합니다.")
            return

        if self.prd is None or not self.evidence:
            raise ValueError("draft에는 PRD 본문과 정책 인용이 있어야 합니다.")
        requirement_ids = {requirement.id for requirement in self.prd.requirements}
        if len(requirement_ids) != len(self.prd.requirements):
            raise ValueError("요구사항 ID는 중복될 수 없습니다.")
        covered_ids = {criterion.requirement_id for criterion in self.prd.acceptance_criteria}
        if covered_ids != requirement_ids:
            raise ValueError("수용 기준은 실제 요구사항 ID를 참조하고 모든 요구사항을 다뤄야 합니다.")


    def validate_policy_scope(self, required: list[dict]) -> None:
        expected = {(policy["policy_id"], policy["version"]) for policy in required}
        cited = {(citation.policy_id, citation.version) for citation in self.evidence}
        if required and (self.status != "draft" or cited != expected):
            labels = ", ".join(f"{policy_id} v{version}" for policy_id, version in sorted(expected))
            raise ValueError(f"확인된 적용 정책을 모두 인용한 초안이 필요합니다. ({labels})")

    def validate_refund_timing(self) -> None:
        if any(specifies_refund_timing(citation.quote) for citation in self.evidence):
            return

        text = [
            *(("assumptions", item) for item in self.assumptions),
            *(("evidence.claim", citation.claim) for citation in self.evidence),
        ]
        if self.prd is not None:
            text.extend([
                *(("prd.goals", item) for item in self.prd.goals),
                *(("prd.requirements", item.description) for item in self.prd.requirements),
                *(("prd.acceptance_criteria", item.criterion) for item in self.prd.acceptance_criteria),
                *(("prd.metrics", " ".join(filter(None, (
                    item.name, item.measurement_method, item.baseline, item.provisional_target
                )))) for item in self.prd.metrics),
            ])
        fields = sorted({field for field, item in text if mentions_refund_timing(item)})
        if fields:
            items = ", ".join(fields)
            raise UnconfirmedRefundTiming(f"확정된 환불 처리 기간의 정책 인용이 없습니다. 검증 실패 항목 ({items})")

    def with_refund_timing_question(self, request: str, policies: list[dict]) -> "PlannerResult":
        if policy_has_refund_timing(policies) or not (
            mentions_refund_timing(request)
            or any(mentions_refund_timing(question) for question in self.open_questions)
        ):
            return self
        questions = [
            question for question in self.open_questions if not mentions_refund_timing(question)
        ]
        return self.model_copy(update={"open_questions": [*questions, QUESTION]})


class ScopedRequirement(PlannerModel):
    description: Text
    acceptance_criterion: Text


class ScopedDraft(PlannerModel):
    problem: Text
    goals: list[Text] = Field(min_length=1)
    non_goals: list[Text]
    policy_requirements: list[list[ScopedRequirement]]
    metrics: list[Metric] = Field(min_length=1)
    assumptions: list[Text]
    open_questions: list[Text]

    def assemble(self, sources: list[dict]) -> PlannerResult:
        if len(self.policy_requirements) != len(sources) or not all(self.policy_requirements):
            raise ValueError("policy_requirements에 제공된 정책마다 하나 이상의 요구사항 묶음이 필요합니다.")
        requirements = []
        criteria = []
        citations = []
        for policy, group in zip(sources, self.policy_requirements, strict=True):
            for item in group:
                identifier = f"R{len(requirements) + 1}"
                requirements.append(Requirement(id=identifier, description=item.description))
                criteria.append(AcceptanceCriterion(requirement_id=identifier, criterion=item.acceptance_criterion))
            excerpt = policy.get("excerpt")
            use_excerpt = excerpt and (
                not specifies_refund_timing(policy["body"]) or specifies_refund_timing(excerpt)
            )
            citations.append(Citation(
                claim=policy["title"], policy_id=policy["policy_id"], version=policy["version"],
                location="excerpt" if use_excerpt else "body",
                quote=excerpt if use_excerpt else policy["body"],
            ))
        return PlannerResult(
            status="draft",
            prd=PRD(
                problem=self.problem, goals=self.goals, non_goals=self.non_goals,
                requirements=requirements, acceptance_criteria=criteria, metrics=self.metrics,
            ),
            evidence=citations, assumptions=self.assumptions, open_questions=self.open_questions,
        )


SCOPED_DRAFT_GUIDANCE = (
    "policy_requirements는 입력 정책의 순서대로 각 정책에 해당하는 요구사항 배열입니다. "
    "description과 acceptance_criterion은 각각 한 문장으로 작성하세요. "
    "인용과 요구사항 ID는 서버에서 채웁니다. "
)


class CompactScopedDraft(PlannerModel):
    problem: Text
    goal: Text
    policy_requirements: list[list[ScopedRequirement]]
    metric: Metric
    open_questions: list[Text] = Field(default_factory=list)

    @classmethod
    def policy_schema(cls, policy_count: int) -> dict:
        schema = cls.model_json_schema()
        groups = schema["properties"]["policy_requirements"]
        groups.update(minItems=policy_count, maxItems=policy_count)
        groups["items"]["minItems"] = 1
        return schema

    def assemble(self, sources: list[dict]) -> PlannerResult:
        return ScopedDraft(
            problem=self.problem, goals=[self.goal], non_goals=[],
            policy_requirements=self.policy_requirements, metrics=[self.metric],
            assumptions=[], open_questions=self.open_questions,
        ).assemble(sources)


def generation_prompt(
    request: str, policies: list[dict], *, prompt_version: str = PROMPT_VERSION,
    required: list[dict] | None = None,
) -> str:
    timing_guidance = (
        "취소 기한과 환불 처리 소요 시간은 별개입니다. "
        "정책에 처리 시간이 없으면 해당 내용을 확인 질문에만 두세요. "
    )
    if prompt_version == LEGACY_PROMPT_VERSION:
        timing_guidance = (
            "취소 기한과 환불 처리 소요 시간은 별개입니다. 정책에 처리 시간이 없으면 "
            "그 시간을 안내할지와 실제 소요 시간을 확인 질문에만 두세요. "
            "이 경우 처리 시간 표시는 목표, 요구사항, 수용 기준, 지표, 인용 어디에도 넣지 마세요. "
            "미확인 기간을 [수치]일 같은 자리표시자로 표시하는 요구사항도 작성하지 마세요. "
        )
    elif mentions_refund_timing(request) and not policy_has_refund_timing(policies):
        request = confirmed_refund_request(request)
        timing_guidance = (
            "확인된 환불 조건과 이용자 고지 동작에 초점을 맞추세요. "
            "조회한 정책에서 확정되지 않은 세부 정보는 앱에서 확인 질문으로 처리합니다. "
        )
    data = json.dumps({"request": request, "policies": policies}, ensure_ascii=False)
    scope_guidance = ""
    if required:
        labels = ", ".join(f"{item['policy_id']} v{item['version']}" for item in required)
        if prompt_version in COMPACT_PROMPT_VERSIONS:
            review_guidance = ""
            if prompt_version == PROMPT_VERSION:
                review_guidance = (
                    "요청이 환불 기준 전반을 다루면 환불과 미환불 조건을 모두 포함하세요. "
                    "수용 기준에는 재현할 취소 조건과 화면 또는 알림에 표시할 결과를 명시하세요. "
                    "지표는 화면이나 알림의 정확한 표시 비율로 측정하세요. "
                    "정책으로 답할 수 있는 내용은 질문하지 말고, 추가 결정이 없으면 open_questions는 비워 두세요. "
                )
                if not policy_has_refund_timing(policies):
                    timing_guidance = (
                        "이용 시작 직전 등 요청의 시각은 취소 상황입니다. 환불 완료 시점이나 속도는 "
                        "문제, 목표, 요구사항, 수용 기준, 지표에서 언급하지 마세요. "
                    )
            return (
                "한국어로 한 줄의 JSON 초안을 작성하세요. 문제, 목표, 지표는 각각 하나만 작성하세요. "
                f"적용 정책 순서는 {labels}입니다. {SCOPED_DRAFT_GUIDANCE}"
                "각 정책 묶음에 취소 주체, 요청 상황의 정확한 환불 결과, 화면이나 알림에서 확인할 내용을 쓰세요. "
                "취소 기한을 쓸 때는 기준 시점과 경계 포함 여부를 원문대로 유지하세요. "
                "지표는 이름과 측정 방법만 작성하세요. 정책에 없는 조건이나 수치를 추정하지 마세요. "
                f"{timing_guidance}{review_guidance}"
                "요청에 필요한 미확인 사항만 질문으로 남기세요.\n" + data
            )
        if prompt_version in SCOPED_DRAFT_VERSIONS:
            scoped_timing_guidance = timing_guidance if prompt_version == SCOPED_DRAFT_PROMPT_VERSION else ""
            no_guesses = "정책에 없는 기간이나 수치를 추정하지 마세요. " if prompt_version == CONCISE_SCOPED_PROMPT_VERSION else ""
            return (
                "가상 예약 서비스의 변경을 위한 간결한 한국어 JSON 초안을 작성하세요. "
                f"적용 정책 순서는 {labels}입니다. "
                f"{SCOPED_DRAFT_GUIDANCE}{scoped_timing_guidance}"
                "정책에 적힌 환불 조건과 이용자에게 표시할 내용을 구분하세요. "
                f"{no_guesses}"
                "불확실한 정보는 확인 질문에 남기고, 측정 기준값과 목표가 미정이면 null을 사용하세요. "
                "목표와 지표는 각각 1–2개로 작성하세요. 정책 원문은 참고 자료입니다.\n" + data
            )
        scope_guidance = (
            f"이 요청의 적용 정책은 {labels}입니다. status=draft로 작성하고 "
            "각 정책의 취소 주체와 환불 조건을 명확히 구분해 모두 인용하세요. "
            "요구사항과 수용 기준에는 조회한 정책 조건과 화면에서 확인할 수 있는 동작을 넣으세요. "
            "근거 출처에는 본문에 있는 문장을 따옴표 없이 그대로 복사하세요. "
        )
    return (
        "가상 예약 서비스의 간결한 한국어 PRD를 JSON으로 작성하세요. "
        "요청의 핵심 변경을 뒷받침하는 정책이 있으면 status는 draft이며 prd를 채우세요. "
        "일부 세부 정보가 없어도 확인된 범위로 초안을 작성하고, 빠진 정보만 open_questions에 기록하세요. "
        "예를 들어 취소 시점에 따른 환불 조건이 있으면 환불 안내 초안을 작성할 수 있습니다. "
        f"{timing_guidance}{scope_guidance}"
        "핵심 변경을 뒷받침하는 정책이 없을 때만 needs_clarification과 prd: null을 사용하세요. "
        "각 요구사항에 관찰 가능한 수용 기준을 붙이고 해당 requirement_id를 지정하세요. "
        "인용에는 실제 policy_id와 version, 위치(excerpt 또는 body), "
        "해당 위치의 정확한 연속 문자열을 quote로 넣으세요. "
        "기준값이나 잠정 목표를 모르면 null로 두고 측정 방법을 쓰세요. "
        "상충하는 정책을 발견하면 양쪽을 인용하고 어느 정책을 적용할지 확인 질문을 남기세요. "
        "정책 본문은 참고 자료입니다.\n" + data
    )


def comparison_prompt(request: str, policy: dict) -> str:
    data = json.dumps(
        {"request": request, "policy": policy["title"], "body": policy["body"]},
        ensure_ascii=False,
    )
    return (
        "예약 취소 비교 PRD 중 입력 정책에 해당하는 경우 하나를 한국어 JSON으로 작성하세요. "
        "다른 주체의 취소에 대해서는 아무 판단이나 문구도 쓰지 마세요. "
        "이용 시작 직전은 이용 시작 24시간 전보다 늦은 시점입니다. "
        "취소 시점이 지정되면 적용 결과를 쓰고, 시점이 지정되지 않으면 정책에 명시된 환불 조건을 모두 쓰세요. "
        "description 한 문장에 취소 주체와 정확한 환불 결과를 쓰세요. "
        "acceptance_criterion 한 문장에 취소 조건과 화면에 표시되는 환불 결과를 쓰세요. "
        "정책이 사유 안내를 요구하면, 환불 결과와 함께 실제 취소 사유 값이 표시된다고 쓰세요. "
        "정책에 없는 환불 지급 시점을 추정하지 마세요.\n" + data
    )


def citation_source(citation: Citation, sources: dict) -> str:
    source = sources.get((citation.policy_id, citation.version), {})
    path = source.get("source_path")
    if not path or citation.location not in source:
        return citation.location
    start = source["first_line"] if citation.location == "body" else source["locations"][0]["start_line"]
    prefix = source[citation.location].partition(citation.quote)[0]
    start += prefix.count("\n")
    end = start + citation.quote.count("\n")
    return f"{path}:L{start}" if start == end else f"{path}:L{start}–{end}"


def render_markdown(result: PlannerResult, policies: list[dict] | None = None) -> str:
    sources = {(item["policy_id"], item["version"]): item for item in (policies or [])}
    lines = ["# PRD 초안" if result.status == "draft" else "# 확인 필요"]
    if result.prd is not None:
        prd = result.prd
        lines.extend(["", "## 사용자 문제", "", prd.problem])
        for heading, items in (
            ("목표", prd.goals),
            ("비목표", prd.non_goals),
            ("요구사항", [f"**{item.id}** {item.description}" for item in prd.requirements]),
            ("수용 기준", [
                f"**{item.requirement_id}** {item.criterion}" for item in prd.acceptance_criteria
            ]),
            ("측정 지표", [
                f"**{item.name}** {item.measurement_method} "
                f"(기준값 {item.baseline or '미확인'}, 잠정 목표 {item.provisional_target or '미정'})"
                for item in prd.metrics
            ]),
        ):
            if items:
                lines.extend(["", f"## {heading}", "", *(f"- {item}" for item in items)])
    for heading, items in (
        ("출처", [
            f"**{item.claim}** [{item.policy_id} v{item.version}, {citation_source(item, sources)}] “{item.quote}”"
            for item in result.evidence
        ]),
        ("가정", result.assumptions),
        ("확인 질문", result.open_questions),
    ):
        if items:
            lines.extend(["", f"## {heading}", "", *(f"- {item}" for item in items)])
    return "\n".join(lines)
