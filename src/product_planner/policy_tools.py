from dataclasses import asdict, dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError


@dataclass(frozen=True)
class Policy:
    policy_id: str
    title: str
    version: str
    excerpt: str
    body: str
    keywords: tuple[str, ...]


POLICIES = (
    Policy(
        "REFUND-001", "이용자 예약 취소 및 환불", "1.0",
        "이용 시작 24시간 전까지 취소하면 전액 환불한다.",
        "이용 시작 24시간 전까지 취소하면 전액 환불한다. 이후에는 환불하지 않는다.",
        ("예약", "취소", "환불", "이용자", "고객", "cancellation", "refund"),
    ),
    Policy(
        "REFUND-002", "운영자 예약 취소 및 환불", "1.0",
        "운영자가 예약을 취소하면 결제 금액을 전액 환불한다.",
        "운영자가 예약을 취소하면 결제 금액을 전액 환불하고 이용자에게 취소 사유를 알린다.",
        ("예약", "취소", "환불", "운영자", "사업자", "operator"),
    ),
)


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=10)


class GetArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    policy_id: str = Field(min_length=1)
    version: str = Field(min_length=1)


def search_policy(query: str, limit: int) -> dict:
    """Search the fictional reservation policies by keyword."""
    normalized = query.casefold()
    ranked = sorted(
        ((sum(word in normalized for word in policy.keywords), policy) for policy in POLICIES),
        key=lambda match: -match[0],
    )
    return {
        "results": [
            {field: getattr(policy, field) for field in ("policy_id", "title", "version", "excerpt")}
            for score, policy in ranked[:limit]
            if score > 0
        ]
    }


def get_policy(policy_id: str, version: str) -> dict:
    """Read the complete reservation policy for the given ID and version."""
    for policy in POLICIES:
        if (policy.policy_id, policy.version) == (policy_id, version):
            result = asdict(policy)
            del result["keywords"]
            return result
    return {"error": {"code": "policy_not_found", "retryable": False}}


REGISTRY = {
    "search_policy": (SearchArguments, search_policy),
    "get_policy": (GetArguments, get_policy),
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": handler.__doc__,
            "parameters": arguments.model_json_schema(),
        },
    }
    for name, (arguments, handler) in REGISTRY.items()
]


class PolicyBackend(Protocol):
    async def search_policy(self, query: str, limit: int) -> dict: ...

    async def get_policy(self, policy_id: str, version: str) -> dict: ...


def validate_tool(name: str, arguments: dict) -> tuple[dict, dict | None]:
    registered = REGISTRY.get(name)
    if registered is None:
        return {}, {"error": {"code": "tool_not_allowed", "retryable": False}}
    schema, _ = registered
    try:
        return schema.model_validate(arguments).model_dump(), None
    except ValidationError:
        return {}, {"error": {"code": "invalid_arguments", "retryable": True}}


def execute_tool(name: str, arguments: dict) -> dict:
    validated, error = validate_tool(name, arguments)
    if error is not None:
        return error
    return REGISTRY[name][1](**validated)


async def run_tool(
    name: str,
    arguments: dict,
    cache: dict,
    backend: PolicyBackend | None,
    *,
    recorded_result: dict | None = None,
) -> dict:
    validated, error = validate_tool(name, arguments)
    if error is not None:
        return error
    key = (name, tuple(sorted(validated.items())))
    if recorded_result is not None:
        cache[key] = recorded_result
    if key not in cache:
        cache[key] = (
            REGISTRY[name][1](**validated)
            if backend is None else await getattr(backend, name)(**validated)
        )
    return cache[key]
