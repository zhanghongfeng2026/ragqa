from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .loader import TextBlock

HEADING_RE = re.compile(
    r"^(第[一二三四五六七八九十百]+[章节编]|[一二三四五六七八九十]+、|\d+(\.\d+)*[、.．\s])"
)
ARTICLE_RE = re.compile(r"第[一二三四五六七八九十百]+条")
SENTENCE_RE = re.compile(r"[^。！？；!?;\n]+[。！？；!?;]?")

CHUNKER_VERSION = 5


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    index: int
    page: int | None
    heading: str
    label: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _is_heading(unit: str) -> bool:
    return len(unit) <= 40 and bool(HEADING_RE.match(unit))


def _split_units(text: str, size: int) -> list[str]:
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph) <= size:
            units.append(paragraph)
            continue
        buffer = ""
        for sentence in SENTENCE_RE.findall(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) > size:
                if buffer:
                    units.append(buffer)
                    buffer = ""
                units.extend(sentence[i : i + size] for i in range(0, len(sentence), size))
                continue
            if buffer and len(buffer) + len(sentence) > size:
                units.append(buffer)
                buffer = ""
            buffer += sentence
        if buffer:
            units.append(buffer)
    return units


def _make_label(text: str, fallback_index: int) -> str:
    labels: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        match = ARTICLE_RE.match(line)
        if match:
            labels.append(match.group())
            continue
        carried = re.match(r"^（接(第[一二三四五六七八九十百]+条)）", line)
        if carried:
            labels.append(carried.group(1))
    labels = list(dict.fromkeys(labels))
    if len(labels) == 1:
        return labels[0]
    if labels:
        return f"{labels[0]}～{labels[-1]}"
    return f"第 {fallback_index + 1} 段"


def chunk_document(
    doc_id: str,
    doc_name: str,
    blocks: list[TextBlock],
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    heading = ""

    def flush(body: str, page: int | None) -> None:
        body = body.strip()
        if not body:
            return
        index = len(chunks)
        text = f"{heading}\n{body}" if heading else body
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::{index}",
                doc_id=doc_id,
                doc_name=doc_name,
                index=index,
                page=page,
                heading=heading,
                label=_make_label(body, index),
                text=text,
            )
        )

    for block in blocks:
        body = ""
        last_unit = ""
        last_article = ""
        for unit in _split_units(block.text, size):
            if _is_heading(unit):
                flush(body, block.page)
                body = ""
                last_unit = ""
                heading = unit
                continue
            article_match = ARTICLE_RE.match(unit)
            overflow = bool(body) and len(body) + len(unit) + 1 > size
            # 遇到新条文且当前块已过半就断开，让一块尽量对应一两条法规
            new_article = bool(body) and bool(article_match) and len(body) >= size * 0.5
            if new_article:
                flush(body, block.page)
                body = ""
                last_unit = ""
            elif overflow:
                flush(body, block.page)
                carried = last_unit if len(last_unit) <= overlap * 3 else ""
                if carried and ARTICLE_RE.match(carried):
                    body = carried
                elif carried:
                    prefix = f"（接{last_article}）\n" if last_article else ""
                    body = prefix + carried
                elif last_article and not article_match:
                    body = f"（接{last_article}）"
                else:
                    body = ""
                last_unit = ""
            if article_match:
                last_article = article_match.group()
            body = f"{body}\n{unit}".strip() if body else unit
            last_unit = unit
        flush(body, block.page)

    return chunks
