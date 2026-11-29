from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"[a-zA-Z]+|\d+(?:\.\d+)?|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    # 中文按相邻两个字切，省掉分词库
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        piece = match.group()
        if "\u4e00" <= piece[0] <= "\u9fff":
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece)
    return tokens


class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokens) for tokens in corpus_tokens]
        self.doc_lens = [len(tokens) for tokens in corpus_tokens]
        self.avg_len = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0

        doc_freq: Counter[str] = Counter()
        for tokens in corpus_tokens:
            doc_freq.update(set(tokens))
        total = len(corpus_tokens)
        self.idf = {
            term: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.doc_lens), dtype=np.float32)
        if not self.doc_lens or not self.avg_len:
            return result
        for term in tokenize(query):
            idf = self.idf.get(term)
            if not idf:
                continue
            for i, freqs in enumerate(self.term_freqs):
                freq = freqs.get(term, 0)
                if not freq:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avg_len)
                result[i] += idf * freq * (self.k1 + 1) / (freq + norm)
        return result


def _rank(scores: np.ndarray) -> list[int]:
    return list(np.argsort(-scores))


class HybridRetriever:
    def __init__(self, chunks: list, embeddings: np.ndarray | None = None):
        self.chunks = chunks
        self.bm25 = BM25([tokenize(chunk.text) for chunk in chunks])
        self.embeddings = embeddings
        self.use_vector = embeddings is not None and len(embeddings) == len(chunks)

    def search(
        self, query: str, top_k: int = 5, query_vector: np.ndarray | None = None
    ) -> list[dict]:
        keyword_scores = self.bm25.scores(query)
        keyword_rank = _rank(keyword_scores)

        vector_scores = np.zeros(len(self.chunks), dtype=np.float32)
        vector_rank: list[int] = []
        if self.use_vector and query_vector is not None:
            vector_scores = self.embeddings @ query_vector.astype(np.float32)
            vector_rank = _rank(vector_scores)

        fused = np.zeros(len(self.chunks), dtype=np.float32)
        # RRF：只用名次融合，避免 BM25 分数和余弦相似度量纲不同
        for position, index in enumerate(keyword_rank):
            fused[index] += 1 / (60 + position + 1)
        for position, index in enumerate(vector_rank):
            fused[index] += 1 / (60 + position + 1)

        results = []
        for index in _rank(fused)[:top_k]:
            if fused[index] <= 0:
                continue
            results.append({"chunk": self.chunks[index], "score": float(fused[index])})
        return results
