from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json

from .llm import DEFAULT_GEMINI_MODEL, answer_question
from .store import VectorStore

HTML_PAGE = """<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>local-doc-qa</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 780px; margin: 40px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    h1 { font-size: 1.5rem; margin-bottom: 16px; }
    form { display: flex; gap: 8px; margin-bottom: 24px; }
    input { flex: 1; padding: 10px 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 1rem; }
    button { padding: 10px 18px; border-radius: 8px; border: none; background: #38bdf8; color: #0f172a; font-weight: 600; cursor: pointer; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    .meta { font-size: 0.85rem; color: #94a3b8; margin-bottom: 8px; }
    .source { font-size: 0.9rem; border-top: 1px solid #334155; padding-top: 10px; margin-top: 10px; color: #cbd5e1; }
  </style>
</head>
<body>
  <h1>local-doc-qa</h1>
  <form id="qa-form">
    <input id="question" type="text" placeholder="İndekslenen belgeler hakkında bir soru sor..." required>
    <button type="submit">Sor</button>
  </form>
  <div id="output"></div>
  <script>
    const form = document.getElementById("qa-form");
    const output = document.getElementById("output");
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = document.getElementById("question").value.trim();
      if (!q) return;
      output.innerHTML = "<div class='card'>Aranıyor...</div>";
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({question: q})
      });
      const data = await res.json();
      const sources = (data.sources || []).map((s, i) =>
        `<div class="source"><strong>[${i + 1}] ${s.source}</strong> (skor: ${s.score})<p>${s.text}</p></div>`
      ).join("");
      output.innerHTML = `
        <div class="card">
          <div class="meta">Motor: ${data.engine}</div>
          <p>${data.answer}</p>
          ${sources}
        </div>`;
    });
  </script>
</body>
</html>
"""


def run_server(index_path: Path, host: str = "127.0.0.1", port: int = 8080, model: str = DEFAULT_GEMINI_MODEL) -> None:
    store = VectorStore.load(index_path)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/ask":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            question = str(body.get("question", "")).strip()
            top_k = int(body.get("top_k", 4))
            hits = store.search(question, top_k=top_k)
            answer, engine = answer_question(question, hits, model=model)
            self._send_json(
                200,
                {
                    "question": question,
                    "answer": answer,
                    "engine": engine,
                    "sources": [asdict(h) for h in hits],
                },
            )

        def log_message(self, format: str, *args) -> None:
            return

    server = HTTPServer((host, port), Handler)
    print(f"local-doc-qa şu adreste çalışıyor: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
