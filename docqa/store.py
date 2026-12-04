from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import re

import numpy as np

from .chunker import Chunk

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9\u00c0-\u024f]+")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "can", "into", "about",
    "bir", "ve", "ile", "icin", "olan", "olarak", "daha", "gibi", "bu", "su",
}


@dataclass
class SearchHit:
    source: str
    index: int
    text: str
    score: float


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class VectorStore:
    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        vocab: dict[str, int] | None = None,
        idf: np.ndarray | None = None,
        matrix: np.ndarray | None = None,
    ) -> None:
        self.chunks = chunks or []
        self.vocab = vocab or {}
        self.idf = idf if idf is not None else np.array([], dtype=np.float32)
        self.matrix = matrix if matrix is not None else np.zeros((0, 0), dtype=np.float32)

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> "VectorStore":
        if not chunks:
            return cls()

        tokenized = [tokenize(c.text) for c in chunks]
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized:
            doc_freq.update(set(tokens))

        vocab = {term: i for i, term in enumerate(sorted(doc_freq.keys()))}
        n_docs = len(chunks)
        n_terms = len(vocab)

        idf = np.zeros(n_terms, dtype=np.float32)
        for term, idx in vocab.items():
            idf[idx] = math.log((n_docs + 1) / (doc_freq[term] + 1)) + 1.0

        matrix = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row_idx, tokens in enumerate(tokenized):
            if not tokens:
                continue
            counts = Counter(tokens)
            total = float(len(tokens))
            for term, count in counts.items():
                col = vocab[term]
                matrix[row_idx, col] = (count / total) * idf[col]
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0:
                matrix[row_idx] /= norm

        return cls(chunks=chunks, vocab=vocab, idf=idf, matrix=matrix)

    def search(self, query: str, top_k: int = 4) -> list[SearchHit]:
        if not self.chunks or not self.vocab:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        counts = Counter(tokens)
        total = float(len(tokens))
        for term, count in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                q_vec[idx] = (count / total) * self.idf[idx]

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0:
            return []
        q_vec /= q_norm

        scores = self.matrix @ q_vec
        ranked = np.argsort(scores)[::-1][:top_k]
        hits = []
        for idx in ranked:
            score = float(scores[idx])
            if score <= 0:
                continue
            chunk = self.chunks[int(idx)]
            hits.append(
                SearchHit(
                    source=chunk.source,
                    index=chunk.index,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
        return hits

    def save(self, path: Path) -> None:
        payload = {
            "chunks": [asdict(c) for c in self.chunks],
            "vocab": self.vocab,
            "idf": self.idf.tolist(),
            "matrix": self.matrix.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in payload["chunks"]]
        vocab = {k: int(v) for k, v in payload["vocab"].items()}
        idf = np.array(payload["idf"], dtype=np.float32)
        matrix = np.array(payload["matrix"], dtype=np.float32)
        return cls(chunks=chunks, vocab=vocab, idf=idf, matrix=matrix)
