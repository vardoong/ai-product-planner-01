import argparse
import asyncio
import json
from pathlib import Path

from ollama import AsyncClient

from .policy_search import DEFAULT_EMBEDDING_MODEL, index_documents
from .worker import local_store


async def main():
    parser = argparse.ArgumentParser(description="Markdown 정책 문서를 로컬 검색에 색인합니다.")
    parser.add_argument("directory", type=Path, nargs="?", default=Path("policies"))
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()
    store = local_store()
    await store.migrate()
    client = AsyncClient(host="http://127.0.0.1:11434", timeout=90)
    result = await index_documents(store, client, args.model, args.directory)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
