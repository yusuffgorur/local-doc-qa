import json
import os
import re
import urllib.error
import urllib.request

from .store import SearchHit, tokenize

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    context_blocks = []
    for i, hit in enumerate(hits, start=1):
        context_blocks.append(f"[{i}] ({hit.source})\n{hit.text}")
    context = "\n\n".join(context_blocks)
    return (
        "Answer the question using only the provided sources. "
        "Cite source numbers like [1] where relevant. "
        "If the sources do not contain the answer, say so clearly.\n\n"
        f"Sources:\n{context}\n\nQuestion: {question}"
    )


def call_gemini(prompt: str, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        return "No response returned by model."
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def extractive_answer(question: str, hits: list[SearchHit], max_sentences: int = 3) -> str:
    if not hits:
        return "No matching passages found in the indexed documents."

    query_terms = set(tokenize(question))
    scored_sentences = []

    for idx, hit in enumerate(hits, start=1):
        sentences = re.split(r"(?<=[.!?])\s+", hit.text)
        for sentence in sentences:
            cleaned = sentence.strip()
            if len(cleaned) < 20:
                continue
            overlap = len(query_terms.intersection(tokenize(cleaned)))
            score = overlap + hit.score
            scored_sentences.append((score, idx, cleaned))

    if not scored_sentences:
        return f"{hits[0].text[:350]} [1]"

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    chosen = scored_sentences[:max_sentences]
    return " ".join(f"{sent} [{src_idx}]" for _, src_idx, sent in chosen)


def answer_question(
    question: str,
    hits: list[SearchHit],
    model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[str, str]:
    if not hits:
        return "No relevant context found in the indexed documents.", "none"

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        prompt = build_prompt(question, hits)
        try:
            return call_gemini(prompt, api_key=api_key, model=model), f"gemini:{model}"
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
            pass

    return extractive_answer(question, hits), "local-extractive"
