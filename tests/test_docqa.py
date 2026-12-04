from pathlib import Path
import os
import tempfile
import unittest

from docqa.chunker import chunk_documents
from docqa.llm import answer_question
from docqa.loader import Document, load_directory
from docqa.store import VectorStore


class TestDocQA(unittest.TestCase):
    def test_index_search_and_reload(self) -> None:
        docs = [
            Document(source="a.md", content="Python uses virtual environments to isolate project packages cleanly."),
            Document(source="b.md", content="Cosine similarity measures the angle between two TF-IDF vectors."),
        ]
        chunks = chunk_documents(docs, chunk_size=50, overlap=10)
        store = VectorStore.from_chunks(chunks)

        hits = store.search("How does cosine similarity work?")
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].source, "b.md")

        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "index.json"
            store.save(idx_path)
            reloaded = VectorStore.load(idx_path)
            hits2 = reloaded.search("virtual environments")
            self.assertEqual(hits2[0].source, "a.md")

    def test_local_extractive_fallback(self) -> None:
        docs = [
            Document(source="rag.md", content="RAG splits documents into overlapping chunks and retrieves relevant passages with cosine similarity."),
        ]
        store = VectorStore.from_chunks(chunk_documents(docs))
        hits = store.search("overlapping chunks")

        prev = os.environ.pop("GEMINI_API_KEY", None)
        try:
            answer, engine = answer_question("What does RAG do with chunks?", hits)
            self.assertEqual(engine, "local-extractive")
            self.assertIn("[1]", answer)
        finally:
            if prev is not None:
                os.environ["GEMINI_API_KEY"] = prev

    def test_load_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "note.txt").write_text("SQLite stores data in a single file.", encoding="utf-8")
            (root / "ignore.bin").write_bytes(b"\x00\x01")
            docs = load_directory(root)
            self.assertEqual(len(docs), 1)
            self.assertIn("SQLite", docs[0].content)


if __name__ == "__main__":
    unittest.main()
