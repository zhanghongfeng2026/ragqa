from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import SUPPORTED_SUFFIXES


@dataclass
class TextBlock:
    text: str
    page: int | None = None


def load_blocks(path: Path) -> list[TextBlock]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"暂不支持 {suffix}，目前支持：txt / md / pdf / docx")
    if suffix in (".txt", ".md"):
        return [TextBlock(_read_text(path))]
    if suffix == ".pdf":
        return _read_pdf(path)
    return [TextBlock(_read_docx(path))]


def _read_text(path: Path) -> str:
    # 国内文档常见 gb18030，按顺序试
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _read_pdf(path: Path) -> list[TextBlock]:
    from pypdf import PdfReader

    blocks: list[TextBlock] = []
    for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            blocks.append(TextBlock(text, page=page_number))
    return blocks


def _read_docx(path: Path) -> str:
    from docx import Document

    document = Document(str(path))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append("\t".join(cell.text for cell in row.cells))
    return "\n\n".join(p for p in parts if p.strip())
