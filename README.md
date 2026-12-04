# local-doc-qa

Lightweight RAG assistant for querying local PDF, Markdown, and text files from the terminal or a local web interface.

## How it works

1. Extracts text from `.pdf`, `.md`, and `.txt` files
2. Splits documents into overlapping word chunks
3. Builds a TF-IDF vector index using NumPy and retrieves top matches via cosine similarity
4. Generates grounded answers with citations using the Gemini API when `GEMINI_API_KEY` is set, or falls back to local extractive answering offline

## Setup

```bash
pip install -r requirements.txt
```

Optional: set `GEMINI_API_KEY` to enable generative answers via Gemini:

```bash
export GEMINI_API_KEY="your_api_key"
```

## Usage

Index a folder of documents:

```bash
python -m docqa index ./sample_docs
```

Ask a question from the CLI:

```bash
python -m docqa ask "How does RAG retrieve passages?"
```

Start the local web UI:

```bash
python -m docqa serve --port 8080
```

## Tests

```bash
python -m unittest discover -s tests -v
```
