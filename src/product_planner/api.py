import os
from importlib.resources import files
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import Error as DatabaseError
from pydantic import BaseModel, Field, StringConstraints

from .approvals import ReviewConflict, ReviewSettings, Reviews
from .planner import PlannerResult
from .policy_search import DEFAULT_EMBEDDING_MODEL, DEFAULT_PROJECT
from .store import DraftConflict, Store
from .worker import local_store


class CreateRun(BaseModel):
    request: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]


class ReviseDraft(BaseModel):
    base_version: int = Field(ge=1)
    result: PlannerResult


class CreateApproval(BaseModel):
    draft_version: int = Field(ge=1)
    adapter: Literal["notion", "github"]
    target: Annotated[str, StringConstraints(
        strip_whitespace=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,159}$",
    )]


class DecideApproval(BaseModel):
    decision: Literal["approved", "rejected"]
    content_hash: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def create_app(
    store: Store,
    *,
    policy_project: str | None = None,
    embedding_model: str | None = None,
    review_settings: ReviewSettings | None = None,
) -> FastAPI:
    app = FastAPI(title="AI Product Planner")
    reviews = Reviews(store, review_settings if review_settings is not None else ReviewSettings.from_env())
    bearer = HTTPBearer(auto_error=False)

    def require_reviewer(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if credentials is None or not reviews.settings.authorizes(credentials.credentials):
            raise HTTPException(
                status_code=401, detail="reviewer_unauthorized", headers={"WWW-Authenticate": "Bearer"},
            )

    @app.exception_handler(DatabaseError)
    async def database_error(_request, _error):
        return JSONResponse(status_code=503, content={"detail": "database_unavailable"})

    @app.post("/runs", status_code=202)
    async def create_run(body: CreateRun):
        return await store.enqueue(body.request, policy_project=policy_project, embedding_model=embedding_model)

    @app.get("/runs/{run_id}")
    async def get_run(run_id: UUID):
        run = await store.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run_not_found")
        return run

    @app.post("/runs/{run_id}/drafts", status_code=201)
    async def revise_draft(run_id: UUID, body: ReviseDraft):
        try:
            return await store.revise(run_id, body.base_version, body.result)
        except DraftConflict:
            raise HTTPException(status_code=409, detail="draft_version_conflict") from None
        except LookupError:
            raise HTTPException(status_code=404, detail="run_not_found") from None
        except ValueError:
            raise HTTPException(status_code=422, detail="invalid_draft") from None

    @app.exception_handler(ReviewConflict)
    async def review_conflict(_request, error):
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.get("/review", response_class=HTMLResponse, include_in_schema=False)
    async def review_page():
        return files("product_planner").joinpath("review.html").read_text(encoding="utf-8")

    @app.post("/runs/{run_id}/approvals", status_code=201, dependencies=[Depends(require_reviewer)])
    async def request_approval(run_id: UUID, body: CreateApproval):
        try:
            return await reviews.request(run_id, body.draft_version, body.adapter, body.target)
        except LookupError:
            raise HTTPException(status_code=404, detail="run_not_found") from None

    @app.get("/approvals/{approval_id}", dependencies=[Depends(require_reviewer)])
    async def get_approval(approval_id: UUID):
        try:
            return await reviews.get(approval_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="approval_not_found") from None

    @app.post("/approvals/{approval_id}/decision", dependencies=[Depends(require_reviewer)])
    async def decide_approval(approval_id: UUID, body: DecideApproval):
        try:
            review = await reviews.decide(approval_id, body.decision, body.content_hash)
        except LookupError:
            raise HTTPException(status_code=404, detail="approval_not_found") from None
        if review["status"] != body.decision:
            raise ReviewConflict(f"approval_{review['status']}")
        return review

    return app


app = create_app(
    local_store(),
    policy_project=os.environ.get("PLANNER_POLICY_PROJECT", DEFAULT_PROJECT),
    embedding_model=os.environ.get("PLANNER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
)
