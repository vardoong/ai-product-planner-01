import json
import math
from pathlib import Path

import httpx
from ollama import AsyncClient, ResponseError

from .policy_documents import read_documents
from .refund_scope import select_refund_scope
from .store import Store

DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:0.6b"
DEFAULT_PROJECT = "reservations"
DEFAULT_MIN_SIMILARITY = 0.45

VISIBLE = """
    doc.model = %s AND %s = ANY(doc.projects)
    AND NOT doc.retired AND doc.valid_from <= CURRENT_DATE
    AND (doc.valid_until IS NULL OR CURRENT_DATE < doc.valid_until)
"""


async def embed(client: AsyncClient, model: str, texts: list[str]) -> list[list[float]]:
    vectors = (await client.embed(model=model, input=texts, truncate=False)).embeddings
    if len(vectors) != len(texts) or not vectors or not vectors[0]:
        raise ValueError("embedding response is incomplete")
    dimensions = len(vectors[0])
    for vector in vectors:
        if len(vector) != dimensions or not all(math.isfinite(value) for value in vector) or not any(vector):
            raise ValueError("embedding response contains an invalid vector")
    return vectors


async def index_documents(store: Store, client: AsyncClient, model: str, root: Path) -> dict:
    documents = read_documents(root)
    keys = {(doc.metadata.policy_id, doc.metadata.version) for doc in documents}
    if not documents or len(keys) != len(documents):
        raise ValueError("index requires documents with unique policy IDs and versions")
    sections = [(doc, chunk) for doc in documents for chunk in doc.chunks]
    texts = [" > ".join(chunk.headings) + "\n" + chunk.content for _, chunk in sections]
    vectors = []
    for offset in range(0, len(texts), 32):
        vectors.extend(await embed(client, model, texts[offset:offset + 32]))
    dimensions = len(vectors[0])
    if any(len(vector) != dimensions for vector in vectors):
        raise ValueError("embedding dimension changed during indexing")

    async with await store.connect() as conn:
        await conn.execute("SELECT pg_advisory_xact_lock(735041262)")
        await conn.execute("DELETE FROM policy_indexes WHERE model = %s", (model,))
        await conn.execute(
            "INSERT INTO policy_indexes (model, dimensions) VALUES (%s, %s)",
            (model, dimensions),
        )
        async with conn.cursor() as cur:
            await cur.executemany("""
                INSERT INTO policy_documents (
                    model, policy_id, version, title, source_path, first_line, body,
                    projects, valid_from, valid_until, retired, cancellation_actor
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, [
                (model, meta.policy_id, meta.version, doc.title, doc.source_path, doc.first_line,
                 doc.body, meta.projects, meta.valid_from, meta.valid_until, meta.retired, meta.cancellation_actor)
                for doc in documents for meta in (doc.metadata,)
            ])
            await cur.executemany("""
                INSERT INTO policy_chunks (
                    model, dimensions, policy_id, version, start_line, end_line,
                    heading_path, content_hash, content, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::public.vector)
            """, [
                (model, dimensions, doc.metadata.policy_id, doc.metadata.version, chunk.start_line,
                 chunk.end_line, list(chunk.headings), chunk.content_hash, chunk.content,
                 json.dumps(vector))
                for (doc, chunk), vector in zip(sections, vectors, strict=True)
            ])
    return {"model": model, "dimensions": dimensions, "documents": len(documents), "chunks": len(sections)}


class PolicySearch:
    def __init__(
        self, store: Store, client: AsyncClient, project: str, model: str = DEFAULT_EMBEDDING_MODEL
    ):
        self.store = store
        self.client = client
        self.project = project
        self.model = model

    async def refund_scope(self, request: str) -> dict | None:
        async with await self.store.connect() as conn:
            cursor = await conn.execute(f"""
                SELECT doc.policy_id, doc.version, doc.cancellation_actor
                FROM policy_documents AS doc
                WHERE {VISIBLE}
                ORDER BY doc.policy_id, doc.version
            """, (self.model, self.project))
            return select_refund_scope(request, await cursor.fetchall())

    async def search_policy(self, query: str, limit: int = 5) -> dict:
        async with await self.store.connect() as conn:
            cursor = await conn.execute(
                "SELECT dimensions FROM policy_indexes WHERE model = %s", (self.model,)
            )
            index = await cursor.fetchone()
        if index is None:
            return {"error": {"code": "policy_index_missing", "retryable": False}}

        try:
            vector, = await embed(
                self.client, self.model,
                [f"Instruct: Find relevant provisions in reservation policy documents.\nQuery: {query}"],
            )
        except ValueError:
            return {"error": {"code": "invalid_policy_embedding", "retryable": False}}
        except ResponseError as error:
            return {"error": {"code": "policy_embedding_error", "retryable": error.status_code >= 500}}
        except (ConnectionError, httpx.RequestError):
            return {"error": {"code": "policy_embedding_unavailable", "retryable": True}}
        if len(vector) != index["dimensions"]:
            return {"error": {"code": "policy_embedding_dimension_mismatch", "retryable": False}}

        async with await self.store.connect() as conn:
            cursor = await conn.execute(f"""
                WITH visible AS MATERIALIZED (
                    SELECT doc.policy_id, doc.version, doc.title, doc.source_path,
                           chunk.heading_path, chunk.start_line, chunk.end_line, chunk.content_hash,
                           chunk.content AS excerpt, chunk.embedding,
                           strpos(lower(%s), lower(doc.policy_id)) > 0 AS exact_id
                    FROM policy_documents AS doc
                    JOIN policy_chunks AS chunk USING (model, policy_id, version)
                    WHERE {VISIBLE} AND chunk.dimensions = %s
                ), ranked AS (
                    SELECT policy_id, version, title, source_path, heading_path, start_line,
                           end_line, content_hash, excerpt, exact_id,
                           1 - (embedding OPERATOR(public.<=>) %s::public.vector) AS similarity
                    FROM visible
                )
                SELECT policy_id, version, title, source_path, heading_path, start_line,
                       end_line, content_hash, excerpt, similarity
                FROM ranked
                WHERE exact_id OR similarity >= %s
                ORDER BY exact_id DESC, similarity DESC, policy_id, version, start_line
                LIMIT %s
            """, (query, self.model, self.project, len(vector), json.dumps(vector),
                  DEFAULT_MIN_SIMILARITY, limit))
            return {"results": await cursor.fetchall()}

    async def get_policy(self, policy_id: str, version: str) -> dict:
        async with await self.store.connect() as conn:
            cursor = await conn.execute(f"""
                SELECT doc.policy_id, doc.version, doc.title, doc.source_path, doc.first_line,
                       doc.body, sections.excerpt, sections.locations
                FROM policy_documents AS doc
                JOIN LATERAL (
                    SELECT (array_agg(content ORDER BY start_line))[1] AS excerpt,
                           jsonb_agg(jsonb_build_object(
                               'heading_path', heading_path, 'start_line', start_line,
                               'end_line', end_line, 'content_hash', content_hash
                           ) ORDER BY start_line) AS locations
                    FROM policy_chunks AS chunk
                    WHERE (chunk.model, chunk.policy_id, chunk.version)
                        = (doc.model, doc.policy_id, doc.version)
                ) AS sections ON true
                WHERE {VISIBLE} AND doc.policy_id = %s AND doc.version = %s
            """, (self.model, self.project, policy_id, version))
            result = await cursor.fetchone()
        return result or {"error": {"code": "policy_not_found", "retryable": False}}

    async def can_replay(self, events: list[dict], request: str = "") -> bool:
        documents = {}
        for event in events:
            if event["kind"] == "scope" and event["payload"]["scope"] != await self.refund_scope(request):
                return False
            if event["kind"] != "tool":
                continue
            result = event["payload"]["result"]
            matches = result.get("results", [result] if "body" in result else [])
            for match in matches:
                key = (match["policy_id"], match["version"])
                if key not in documents:
                    documents[key] = await self.get_policy(*key)
                current = documents[key]
                if "body" in match:
                    if current != match:
                        return False
                elif current.get("source_path") != match["source_path"] or not any(
                    all(location[field] == match[field] for field in location)
                    for location in current.get("locations", [])
                ):
                    return False
        return True
