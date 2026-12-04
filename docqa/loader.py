from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class Document:
    source: str
    content: str


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = read_pdf(path)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    return Document(source=str(path), content=text)


def load_directory(root: Path) -> list[Document]:
    docs = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            doc = load_file(path)
            if doc.content.strip():
                docs.append(doc)
    return docs
