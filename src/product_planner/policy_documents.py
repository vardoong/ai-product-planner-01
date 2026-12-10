import hashlib
import re
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .planner import Text

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


class PolicyMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    policy_id: Text
    version: Text
    projects: list[Text] = Field(min_length=1)
    valid_from: date
    valid_until: date | None = None
    retired: bool = False
    cancellation_actor: Literal["customer", "operator"] | None = None

    @model_validator(mode="after")
    def validate_dates(self):
        if self.valid_until is not None and self.valid_until <= self.valid_from:
            raise ValueError("valid_until must be after valid_from")
        return self


@dataclass(frozen=True)
class Chunk:
    headings: tuple[str, ...]
    start_line: int
    end_line: int
    content: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()


@dataclass(frozen=True)
class Document:
    metadata: PolicyMetadata
    title: str
    source_path: str
    first_line: int
    body: str
    chunks: list[Chunk]


def parse_document(text: str, source_path: str) -> Document:
    lines = text.splitlines()
    if not lines or lines[0] != "+++":
        raise ValueError(f"{source_path}: TOML metadata is required")
    try:
        boundary = lines.index("+++", 1)
    except ValueError:
        raise ValueError(f"{source_path}: metadata is missing its closing +++") from None
    metadata = PolicyMetadata.model_validate(tomllib.loads("\n".join(lines[1:boundary])))
    body = lines[boundary + 1:]
    first_line = boundary + 2
    chunks = []
    headings = []
    entries = []
    fence = None
    title = None

    def flush() -> None:
        nonblank = [index for index, (_, line) in enumerate(entries) if line.strip()]
        if nonblank:
            section = entries[nonblank[0]:nonblank[-1] + 1]
            chunks.append(Chunk(
                tuple(name for _, name in headings),
                section[0][0],
                section[-1][0],
                "\n".join(line for _, line in section),
            ))
        entries.clear()

    for number, line in enumerate(body, first_line):
        marker = FENCE.match(line)
        if fence is not None:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = None
            entries.append((number, line))
            continue
        if marker:
            fence = marker[1]
        heading = HEADING.match(line) if not marker else None
        if heading:
            flush()
            level, name = len(heading[1]), heading[2]
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, name))
            if level == 1 and title is None:
                title = name
        else:
            entries.append((number, line))
    flush()
    if not title or not chunks:
        raise ValueError(f"{source_path}: a level-one heading and policy content are required")
    return Document(metadata, title, source_path, first_line, "\n".join(body), chunks)


def read_documents(root: Path) -> list[Document]:
    return [
        parse_document(path.read_text(encoding="utf-8"), path.relative_to(root).as_posix())
        for path in sorted(root.rglob("*.md"))
    ]
