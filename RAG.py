"""
DocuQuery backend.

Serves the single-file frontend (index.html) and exposes:
    POST   /api/upload            multipart "file" (PDF) -> builds an in-memory FAISS index
    POST   /api/ask               {session_id, question}  -> answer + source passages
    DELETE /api/document/<id>     discard an uploaded document
    GET    /api/health            liveness probe

The RAG pipeline mirrors the CLI scripts in this repo (pdf_index.py / rag_engine.py):
    pypdf text extraction -> 700-char chunks with 100 overlap -> BAAI/bge-base-en-v1.5
    embeddings -> FAISS IndexFlatL2 -> top-3 retrieval -> Groq chat completion.

Run:
    pip install -r requirements.txt
    export GROQ_API_KEY="your_key"        # Windows (cmd): set GROQ_API_KEY=your_key
    python server.py
"""
import io
import os
import threading
import uuid
from collections import OrderedDict

import faiss
from flask import Flask, jsonify, request, send_from_directory
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------- configuration ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHUNK_SIZE = 700
OVERLAP = 100
TOP_K = 3
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 20))
MAX_DOCUMENTS = int(os.environ.get("MAX_DOCUMENTS", 20))  # oldest evicted beyond this
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
# Must be a chat-capable model (e.g. llama-3.3-70b-versatile, llama-3.1-8b-instant).
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", 5000))

SYSTEM_PROMPT = (
    "Answer only from the provided PDF context. "
    "If the answer is not in the context, say that you could not find it in the document. "
    "Be concise and use short bullet points when listing items."
)

# ---------------- app + shared state ----------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

print(f"Loading embedding model {EMBED_MODEL} ...")
embedder = SentenceTransformer(EMBED_MODEL)

documents: "OrderedDict[str, dict]" = OrderedDict()
lock = threading.Lock()
_groq_client = None


def get_groq():
    global _groq_client
    if _groq_client is None:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set on the server.")
        _groq_client = Groq(api_key=key)
    return _groq_client


def build_chunks(text: str):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - OVERLAP
    return chunks


# ---------------- frontend (single file: HTML + CSS + JS) ----------------
@app.get("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


# ---------------- API ----------------
@app.get("/api/health")
def health():
    return jsonify(status="ok", documents=len(documents))


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="No file was uploaded."), 400

    raw = f.read()
    if not raw:
        return jsonify(error="The uploaded file is empty."), 400
    if not f.filename.lower().endswith(".pdf") or not raw.startswith(b"%PDF"):
        return jsonify(error="Only valid PDF files are supported."), 400

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            return jsonify(error="This PDF is password-protected."), 400
        pages = len(reader.pages)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as exc:
        return jsonify(error=f"Could not read this PDF: {exc}"), 400

    chunks = build_chunks(text)
    if not chunks:
        return jsonify(
            error="No selectable text found. This looks like a scanned PDF — run OCR on it first."
        ), 422

    try:
        embeddings = embedder.encode(chunks, convert_to_numpy=True).astype("float32")
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
    except Exception as exc:
        return jsonify(error=f"Indexing failed: {exc}"), 500

    session_id = uuid.uuid4().hex
    with lock:
        documents[session_id] = {"index": index, "chunks": chunks, "filename": f.filename, "pages": pages}
        while len(documents) > MAX_DOCUMENTS:
            documents.popitem(last=False)

    return jsonify(session_id=session_id, filename=f.filename, pages=pages, chunks=len(chunks))


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    session_id = data.get("session_id") or ""

    if not question:
        return jsonify(error="Please enter a question."), 400
    if len(question) > 1000:
        return jsonify(error="Question is too long (max 1000 characters)."), 400

    with lock:
        doc = documents.get(session_id)
    if doc is None:
        return jsonify(error="Document not found. Please upload it again."), 404

    try:
        q_emb = embedder.encode([question], convert_to_numpy=True).astype("float32")
        k = min(TOP_K, len(doc["chunks"]))
        _, indices = doc["index"].search(q_emb, k)
        sources = [{"id": int(i), "text": doc["chunks"][i]} for i in indices[0] if i >= 0]
        context = "\n".join(s["text"] for s in sources)

        response = get_groq().chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion:{question}"},
            ],
        )
        return jsonify(answer=response.choices[0].message.content, sources=sources)
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 503
    except Exception as exc:
        return jsonify(error=f"Something went wrong: {exc}"), 500


@app.delete("/api/document/<session_id>")
def delete_document(session_id):
    with lock:
        documents.pop(session_id, None)
    return jsonify(status="deleted")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"File is too large (max {MAX_UPLOAD_MB} MB)."), 413


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)
