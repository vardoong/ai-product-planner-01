import re

ACTORS = {
    "customer": r"이용자|이용객|사용자|고객|예약자",
    "operator": r"운영자|사업자|업체|판매자|서비스\s*측",
}
CANCEL = r"(?:예약(?:을|이)?\s*)?(?:직접\s*)?취소"
PARTICLES = r"(?:이|가|은|는|의|도)?(?![가-힣])"
ROLE_CANCELLATION = {
    actor: re.compile(
        rf"(?:{aliases}){PARTICLES}\s*(?:사정으로\s*)?{CANCEL}"
        rf"|(?:{aliases}){PARTICLES}\s*(?:이용\s*시작\s*)?[^,.;?!]{{0,16}}?"
        r"(?:전까지|전에|이후에|직전에|당일에?)\s*(?:예약을\s*)?취소"
    )
    for actor, aliases in ACTORS.items()
}
REFUND_TOPIC = re.compile(r"예약\s*취소|환불|운영자\s*취소|사업자\s*취소")
REFUND_ID = re.compile(r"(?<![\w-])REFUND-\d+(?![A-Za-z0-9_-])", re.IGNORECASE)
CLARIFY_ACTOR = "예약을 취소하는 주체가 이용자인가요, 운영자인가요?"
CLARIFY_POLICY = "이 요청에 적용되는 정책 문서나 정책 ID와 버전을 알려주실 수 있나요?"


def select_refund_scope(request: str, policies: list[dict]) -> dict | None:
    if not policies or any(policy["cancellation_actor"] is None for policy in policies):
        return None

    explicit = [
        policy for policy in policies
        if re.search(
            rf"(?<![\w-]){re.escape(policy['policy_id'])}(?![A-Za-z0-9_-])",
            request, re.IGNORECASE,
        )
    ]
    if {item.upper() for item in REFUND_ID.findall(request)} - {item["policy_id"].upper() for item in explicit}:
        return {"policies": [], "question": CLARIFY_POLICY}
    actors = {actor for actor, pattern in ROLE_CANCELLATION.items() if pattern.search(request)}
    if explicit:
        referenced = {policy["cancellation_actor"] for policy in explicit}
        if actors and not referenced.issubset(actors):
            return {"policies": [], "question": CLARIFY_ACTOR}
        actors.update(referenced)
    if not actors:
        actors = {
            actor for actor, aliases in ACTORS.items()
            if re.search(rf"취소한\s+(?:{aliases})", request)
        }
    if not actors:
        question = CLARIFY_ACTOR if REFUND_TOPIC.search(request) else CLARIFY_POLICY
        return {"policies": [], "question": question}

    selected = [policy for policy in policies if policy["cancellation_actor"] in actors]
    if {policy["cancellation_actor"] for policy in selected} != actors:
        return {"policies": [], "question": CLARIFY_POLICY}
    return {
        "policies": [{key: policy[key] for key in ("policy_id", "version")} for policy in selected],
        "question": None,
    }
