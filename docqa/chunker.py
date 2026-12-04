from dataclasses import dataclass
import re

from .loader import Document


@dataclass
class Chunk:
    source: str
    index: int
    text: str


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_document(doc: Document, chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
    words = normalize_whitespace(doc.content).split(" ")
    if not words or words == [""]:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []
    idx = 0

    for start in range(0, len(words), step):
        segment = " ".join(words[start : start + chunk_size]).strip()
        if segment:
            chunks.append(Chunk(source=doc.source, index=idx, text=segment))
            idx += 1
        if start + chunk_size >= len(words):
            break

    return chunks


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    result = []
    for doc in docs:
        result.extend(split_document(doc, chunk_size=chunk_size, overlap=overlap))
    return result
