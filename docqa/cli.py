from pathlib import Path
import argparse
import sys

from .chunker import chunk_documents
from .llm import DEFAULT_GEMINI_MODEL, answer_question
from .loader import load_directory
from .server import run_server
from .store import VectorStore

DEFAULT_INDEX = Path(".docqa_index.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docqa")
    sub = parser.add_subparsers(dest="command", required=True)

    idx = sub.add_parser("index")
    idx.add_argument("folder", type=Path)
    idx.add_argument("--out", type=Path, default=DEFAULT_INDEX)
    idx.add_argument("--chunk-size", type=int, default=180)
    idx.add_argument("--overlap", type=int, default=40)

    ask = sub.add_parser("ask")
    ask.add_argument("question", type=str)
    ask.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ask.add_argument("--top-k", type=int, default=4)
    ask.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)

    srv = sub.add_parser("serve")
    srv.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    srv.add_argument("--host", type=str, default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8080)
    srv.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        if not args.folder.exists():
            print(f"Klasör bulunamadı: {args.folder}", file=sys.stderr)
            return 1
        docs = load_directory(args.folder)
        chunks = chunk_documents(docs, chunk_size=args.chunk_size, overlap=args.overlap)
        store = VectorStore.from_chunks(chunks)
        store.save(args.out)
        print(f"{len(docs)} belge, {len(chunks)} parça olarak indekslendi -> {args.out}")
        return 0

    if args.command == "ask":
        if not args.index.exists():
            print(f"İndeks bulunamadı: {args.index}. Önce 'index' komutunu çalıştırın.", file=sys.stderr)
            return 1
        store = VectorStore.load(args.index)
        hits = store.search(args.question, top_k=args.top_k)
        answer, engine = answer_question(args.question, hits, model=args.model)
        print(f"[{engine}]\n{answer}\n")
        if hits:
            print("Kaynaklar:")
            for i, hit in enumerate(hits, start=1):
                print(f"  [{i}] {hit.source} (parça {hit.index}, skor={hit.score})")
        return 0

    if args.command == "serve":
        if not args.index.exists():
            print(f"İndeks bulunamadı: {args.index}. Önce 'index' komutunu çalıştırın.", file=sys.stderr)
            return 1
        run_server(args.index, host=args.host, port=args.port, model=args.model)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
