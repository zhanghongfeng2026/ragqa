from __future__ import annotations

import json
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .chunker import CHUNKER_VERSION, chunk_document
from .embedder import Embedder
from .generator import ExtractiveGenerator, create_generator
from .loader import load_blocks
from .retriever import HybridRetriever

INDEX_JSON = config.INDEX_DIR / "index.json"
VECTORS_NPY = config.INDEX_DIR / "vectors.npy"

COUNT_QUESTION_RE = re.compile(
    r"(多少条|几条|多少章|几章|一共.{0,6}条|总共.{0,6}条|共有.{0,6}条|多少字)"
)
TOTAL_STATED_RE = re.compile(r"(共|总计|合计)\s*[0-9一二三四五六七八九十百]+\s*(条|章)")


class DocQAEngine:
    def __init__(self) -> None:
        config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)

        self.docs: list[dict] = []
        self.chunks: list = []
        self.retriever: HybridRetriever | None = None
        self.embedder = Embedder(config.EMBED_MODEL_PATH)
        self.generator = create_generator()
        self.fallback_generator = ExtractiveGenerator()

        self._build_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self.state = {
            "ready": False,
            "building": False,
            "error": None,
            "built_at": None,
            "vector": False,
        }

    def _files(self) -> list[Path]:
        return sorted(
            path
            for path in config.DOCS_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in config.SUPPORTED_SUFFIXES
        )

    def _signature(self) -> list[dict]:
        return [
            {"name": path.name, "size": path.stat().st_size, "mtime": int(path.stat().st_mtime)}
            for path in self._files()
        ]

    def ensure_index(self, force: bool = False) -> None:
        if not force and self.retriever is not None:
            return
        if not force and INDEX_JSON.exists() and self._load_index():
            return
        self.build_index()

    def build_index(self) -> None:
        with self._build_lock:
            self.state.update(building=True, error=None)
            try:
                docs, chunks = [], []
                for path in self._files():
                    try:
                        blocks = load_blocks(path)
                    except Exception as exc:
                        self.state["error"] = f"读取 {path.name} 失败：{exc}"
                        continue
                    doc_chunks = chunk_document(path.name, path.stem, blocks)
                    if not doc_chunks:
                        continue
                    docs.append(
                        {
                            "doc_id": path.name,
                            "name": path.stem,
                            "file": path.name,
                            "chunks": len(doc_chunks),
                            "chars": sum(len(chunk.text) for chunk in doc_chunks),
                        }
                    )
                    chunks.extend(doc_chunks)

                embeddings = None
                if chunks:
                    embeddings = self.embedder.encode([chunk.text for chunk in chunks])

                self.docs, self.chunks = docs, chunks
                self.retriever = HybridRetriever(chunks, embeddings)
                self.state.update(
                    ready=True,
                    building=False,
                    built_at=datetime.now().isoformat(timespec="seconds"),
                    vector=self.retriever.use_vector,
                )
                self._save_index(embeddings)
            except Exception as exc:
                self.state.update(building=False, ready=False, error=f"{type(exc).__name__}: {exc}")
                raise

    def _save_index(self, embeddings: np.ndarray | None) -> None:
        payload = {
            "built_at": self.state["built_at"],
            "chunker_version": CHUNKER_VERSION,
            "signature": self._signature(),
            "docs": self.docs,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        INDEX_JSON.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        if embeddings is not None:
            np.save(VECTORS_NPY, embeddings)
        elif VECTORS_NPY.exists():
            VECTORS_NPY.unlink()

    def _load_index(self) -> bool:
        try:
            payload = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
            if payload.get("chunker_version") != CHUNKER_VERSION:
                return False
            if payload.get("signature") != self._signature():
                return False
            from .chunker import Chunk

            self.docs = payload["docs"]
            self.chunks = [Chunk(**item) for item in payload["chunks"]]
            embeddings = np.load(VECTORS_NPY) if VECTORS_NPY.exists() else None
            self.retriever = HybridRetriever(self.chunks, embeddings)
            self.state.update(
                ready=True,
                building=False,
                error=None,
                built_at=payload.get("built_at"),
                vector=self.retriever.use_vector,
            )
            return True
        except Exception as exc:
            self.state["error"] = f"读取旧索引失败，将重建：{exc}"
            return False

    def add_document(self, source: Path) -> dict:
        if source.suffix.lower() not in config.SUPPORTED_SUFFIXES:
            raise ValueError(f"不支持的文件类型 {source.suffix}")
        target = config.DOCS_DIR / source.name
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        self.build_index()
        return {"file": target.name, "docs": len(self.docs), "chunks": len(self.chunks)}

    def delete_document(self, file_name: str) -> dict:
        target = config.DOCS_DIR / Path(file_name).name
        if not target.exists():
            raise ValueError(f"文档不存在：{file_name}")
        target.unlink()
        self.build_index()
        return {"deleted": target.name, "docs": len(self.docs), "chunks": len(self.chunks)}

    def ask(self, question: str, top_k: int | None = None) -> dict:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")
        self.ensure_index()
        if not self.retriever or not self.chunks:
            raise ValueError("还没有可用文档，请先往 data/docs 放文件或在网页上传")
        top_k = top_k or config.TOP_K

        started = time.perf_counter()
        query_vector = None
        if self.retriever.use_vector:
            vectors = self.embedder.encode([question])
            if vectors is not None:
                query_vector = vectors[0]
        hits = self.retriever.search(question, top_k=top_k, query_vector=query_vector)
        retrieved_ms = (time.perf_counter() - started) * 1000

        contexts = [
            {
                "n": position,
                "doc_name": hit["chunk"].doc_name,
                "label": hit["chunk"].label,
                "heading": hit["chunk"].heading,
                "page": hit["chunk"].page,
                "text": hit["chunk"].text,
                "score": round(hit["score"], 4),
            }
            for position, hit in enumerate(hits, start=1)
        ]
        if not contexts:
            return {
                "answer": "资料中没有提到相关内容。",
                "citations": [],
                "backend": self.generator.name,
                "model": self.generator.model_label,
                "fallback": False,
                "timings": {"retrieval_ms": round(retrieved_ms), "generation_ms": 0},
            }

        # 计数类问题小模型只会瞎数，原文没写总数就直接拒答
        if COUNT_QUESTION_RE.search(question) and not any(
            TOTAL_STATED_RE.search(ctx["text"]) for ctx in contexts
        ):
            return {
                "answer": "资料中没有明确写出总条数，无法统计。",
                "citations": [],
                "backend": self.generator.name,
                "model": self.generator.model_label,
                "fallback": False,
                "timings": {"retrieval_ms": round(retrieved_ms), "generation_ms": 0},
            }

        generate_started = time.perf_counter()
        used_fallback = False
        with self._gen_lock:
            try:
                answer = self.generator.generate(question, contexts)
            except Exception as exc:
                used_fallback = True
                answer = self.fallback_generator.generate(question, contexts)
                answer = f"{answer}\n\n（本地模型调用失败，已用抽取式兜底：{exc}）"
        generation_ms = (time.perf_counter() - generate_started) * 1000

        answer, cited = self._parse_citations(answer, len(contexts))
        refused = any(
            mark in answer
            for mark in (
                "没有提到",
                "未提及",
                "无法回答",
                "没有相关规定",
                "无法确定",
                "不确定",
                "没有明确",
            )
        )
        citation_fixed = 0
        citation_added = 0
        if not refused:
            if cited:
                answer, citation_fixed = self._realign_citations(answer, contexts)
            answer, citation_added = self._ensure_citations(answer, contexts)
            if citation_fixed or citation_added:
                _, cited = self._parse_citations(answer, len(contexts))
        if not cited and not refused:
            first = contexts[0]
            answer = f"{answer.rstrip()}\n\n（出处：[1]《{first['doc_name']}》{first['label']}）"
            cited = {1}

        citations = []
        for ctx in contexts:
            citations.append(
                {
                    "n": ctx["n"],
                    "doc_name": ctx["doc_name"],
                    "label": ctx["label"],
                    "heading": ctx["heading"],
                    "page": ctx["page"],
                    "text": ctx["text"],
                    "used": ctx["n"] in cited,
                }
            )

        return {
            "answer": self._tidy_answer(answer),
            "citations": citations,
            "backend": self.generator.name,
            "model": self.generator.model_label,
            "fallback": used_fallback,
            "timings": {"retrieval_ms": round(retrieved_ms), "generation_ms": round(generation_ms)},
        }

    @staticmethod
    def _tidy_answer(answer: str) -> str:
        answer = answer.strip()
        for prefix in ("回答：", "答案：", "答："):
            if answer.startswith(prefix):
                answer = answer[len(prefix) :].strip()
        return answer

    @staticmethod
    def _parse_citations(answer: str, max_index: int) -> tuple[str, set[int]]:
        cited: set[int] = set()

        def replace(match: re.Match) -> str:
            numbers: list[int] = []
            for part in re.split(r"[,，、]", match.group(1)):
                part = part.strip()
                if re.fullmatch(r"\d+\s*[-–~]\s*\d+", part):
                    start, end = (int(value) for value in re.split(r"[-–~]", part))
                    if start > end:
                        start, end = end, start
                    numbers.extend(range(start, end + 1))
                elif part.isdigit():
                    numbers.append(int(part))
            numbers = [number for number in numbers if 1 <= number <= max_index]
            if not numbers:
                return match.group(0)
            cited.update(numbers)
            return "".join(f"[{number}]" for number in numbers)

        normalized = re.sub(r"\[(\d+(?:\s*[-–~,，、]\s*\d+)*)\]", replace, answer)
        return normalized, cited

    @staticmethod
    def _realign_citations(answer: str, contexts: list[dict]) -> tuple[str, int]:
        def four_grams(text: str) -> set[str]:
            text = re.sub(r"\[\d+\]", "", text)
            text = re.sub(r"\s+", "", text)
            return {text[i : i + 4] for i in range(max(0, len(text) - 3))}

        # 把模型标的编号和原文比对，标错的改到真正包含这句话的片段
        context_grams = [four_grams(ctx["text"]) for ctx in contexts]
        parts = re.split(r"((?:\s*\[\d+\])+)", answer)
        output: list[str] = []
        fixed = 0

        for part in parts:
            if not part or not re.fullmatch(r"(?:\s*\[\d+\])+", part):
                output.append(part)
                continue

            previous = output[-1] if output else ""
            sentences = [line for line in re.split(r"[。！？；\n]", previous) if line.strip()]
            anchor = (sentences[-1] if sentences else previous)[-120:]
            anchor_grams = four_grams(anchor)
            marks = re.findall(r"\[(\d+)\]", part)
            if not anchor_grams:
                output.append(part)
                continue

            scores = [
                len(anchor_grams & grams) / len(anchor_grams) if grams else 0.0
                for grams in context_grams
            ]
            best = max(range(len(scores)), key=lambda index: scores[index])
            if scores[best] >= 0.3 and str(best + 1) not in marks:
                output.append(f" [{best + 1}]")
                fixed += 1
            else:
                output.append(part)

        return "".join(output), fixed

    @staticmethod
    def _ensure_citations(
        answer: str, contexts: list[dict], threshold: float = 0.42, max_add: int = 4
    ) -> tuple[str, int]:
        def four_grams(text: str) -> set[str]:
            text = re.sub(r"\[\d+\]", "", text)
            text = re.sub(r"\s+", "", text)
            return {text[i : i + 4] for i in range(max(0, len(text) - 3))}

        context_grams = [four_grams(ctx["text"]) for ctx in contexts]
        output: list[str] = []
        added = 0

        segments: list[str] = []
        for segment in re.split(r"(?<=[。！？；\n])", answer):
            if segments and re.fullmatch(r"\s*(?:\[\d+\]\s*)+", segment or ""):
                segments[-1] = segments[-1].rstrip() + " " + segment.strip()
            else:
                segments.append(segment)

        for segment in segments:
            core = segment.strip()
            if (
                added < max_add
                and len(core) >= 12
                and not re.search(r"\[\d+\]", core)
                and not core.endswith(("：", ":"))
                and not core.startswith(("根据", "依据", "综上", "注意"))
            ):
                grams = four_grams(core)
                if grams:
                    scores = [
                        len(grams & context_gram) / len(grams) if context_gram else 0.0
                        for context_gram in context_grams
                    ]
                    best = max(range(len(scores)), key=lambda index: scores[index])
                    if scores[best] >= threshold:
                        matched = re.match(r"^(.*?)([。！？；]?)(\s*)$", segment, re.S)
                        body = matched.group(1).rstrip()
                        segment = f"{body} [{best + 1}]{matched.group(2)}{matched.group(3)}"
                        added += 1
            output.append(segment)

        return "".join(output), added

    def warm_up(self) -> None:
        self.ensure_index()
        self.embedder.load()
        if hasattr(self.generator, "load"):
            self.generator.load()
        try:
            self.generator.generate(
                "预热",
                [
                    {
                        "n": 1,
                        "doc_name": "预热",
                        "label": "",
                        "page": None,
                        "text": "预热",
                    }
                ],
            )
        except Exception:
            pass

    def status(self) -> dict:
        return {
            "ready": self.state["ready"],
            "building": self.state["building"],
            "error": self.state["error"],
            "built_at": self.state["built_at"],
            "backend": self.generator.name,
            "model": self.generator.model_label,
            "vector_search": self.state["vector"] or self.embedder.available,
            "embed_error": self.embedder.error,
            "docs": self.docs,
            "chunk_count": len(self.chunks),
            "top_k": config.TOP_K,
            "chunk_size": config.CHUNK_SIZE,
        }
