<div align="center">

# DocuQuery

### Chat with any PDF — grounded answers, cited sources, zero hallucinated guesswork.

A Retrieval-Augmented Generation (RAG) application. Upload a PDF, and ask questions in plain English. Every answer is generated **only from your document**, and the exact passages used are shown alongside it.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-0f766e)
![Groq](https://img.shields.io/badge/LLM-Groq-f55036)
![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--base--en--v1.5-1b3a66)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Command-Line Pipeline](#command-line-pipeline)
- [Design Notes & Limitations](#design-notes--limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Large language models are fluent but can invent facts. **DocuQuery** constrains the model to your own document using Retrieval-Augmented Generation:

1. Your PDF is split into overlapping text chunks.
2. Each chunk is converted into a semantic vector with a BGE embedding model.
3. When you ask a question, the most relevant chunks are retrieved from a FAISS index.
4. Only those chunks are handed to the LLM as context, with an instruction to answer strictly from them.

The result is a fast, transparent document assistant — useful for policies, regulations, research papers, manuals, contracts, and study material.

## Features

- **Bring your own document** — upload any text-based PDF through a drag-and-drop interface; nothing is hard-coded.
- **Grounded answers** — the model is instructed to answer only from retrieved context and to say so when the answer is missing.
- **Transparent sources** — expand "View source passages" on any answer to see exactly which text was used.
- **Live indexing feedback** — upload progress and document stats (pages, chunks, size) at a glance.
- **Replace or remove** a document at any time; sessions are isolated from each other.
- **Professional, responsive UI** — plain HTML, CSS and JavaScript (no build step), accessible and mobile-friendly.
- **Safe rendering** — model output is HTML-escaped before display.
- **Input validation** — PDF signature check, size limit, encrypted/scanned-PDF detection, friendly error messages.
- **Standalone CLI scripts** — the original command-line pipeline is kept for scripting and experimentation.

## How It Works

```mermaid
flowchart LR
    subgraph Indexing["Upload & Indexing"]
        A[PDF upload] --> B[pypdf text extraction]
        B --> C["Chunking<br/>700 chars · 100 overlap"]
        C --> D["Embeddings<br/>BAAI/bge-base-en-v1.5"]
        D --> E[(FAISS IndexFlatL2<br/>per session)]
    end

    subgraph Query["Question Answering"]
        Q[User question] --> QE[Embed question]
        QE --> S[Top-3 similarity search]
        E --> S
        S --> P["Prompt = context + question"]
        P --> L["Groq LLM"]
        L --> R[Answer + source passages]
    end
```

| Stage | Detail |
|---|---|
| Extraction | `pypdf` reads text from every page |
| Chunking | Fixed window of 700 characters with 100-character overlap |
| Embedding | `BAAI/bge-base-en-v1.5` (768-dimensional) via `sentence-transformers` |
| Vector store | `faiss.IndexFlatL2` (exact L2 search), held in memory per uploaded document |
| Retrieval | Top-3 nearest chunks |
| Generation | Groq chat completion with a system prompt restricting answers to the context |

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, vanilla JavaScript (ES2018) |
| Backend | Python, Flask |
| PDF parsing | pypdf |
| Embeddings | sentence-transformers · BAAI/bge-base-en-v1.5 |
| Vector search | FAISS (CPU) |
| LLM inference | Groq API |

## Project Structure

```
.
├── index.html          # Complete frontend in one file (HTML + CSS + JS)
├── server.py           # Flask backend: upload/index/ask API + serves index.html
├── requirements.txt    # Python dependencies
│
├── pdf_index.py        # CLI: index document.pdf into faiss_index/
├── rag_engine.py       # CLI: interactive Q&A over the CLI-built index
├── chunks.py           # Utility: export chunks.pkl -> chunks.json
├── vectors.py          # Utility: inspect the FAISS index
├── main.py             # CLI entry point (imports the modules above)
│
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python **3.9+**
- A free [Groq API key](https://console.groq.com/keys)
- ~1 GB of free disk space (the embedding model is downloaded on first run)

### Installation

```bash
# 1. Clone
git clone https://github.com/chaitanya-kondemsetti/docuquery-pdf-rag.git
cd docuquery-pdf-rag

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the web app

```bash
# Set your key (never commit it)
export GROQ_API_KEY="your_groq_api_key"      # Windows (cmd):  set GROQ_API_KEY=your_groq_api_key
                                             # Windows (PowerShell): $env:GROQ_API_KEY="your_groq_api_key"
python server.py
```

Open **http://127.0.0.1:5000** in your browser. The first start downloads the embedding model, so give it a minute.

## Usage

1. **Upload** — drag a PDF onto the left panel (or click to browse).
2. **Wait for indexing** — you will see the page and chunk counts when it is ready.
3. **Ask** — type a question or pick a suggestion. Press `Enter` to send, `Shift + Enter` for a new line.
4. **Verify** — click *View source passages* under an answer to check the evidence.
5. **Switch documents** — use *Replace* or *Remove* in the document card.

> **Tip:** Specific questions ("What is the minimum attendance for exams?") retrieve better than broad ones ("Summarize everything"), because only the top-3 chunks are sent to the model.

## Configuration

All settings are optional environment variables.

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — *(required)* | Your Groq API key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Any Groq **chat** model (e.g. `llama-3.1-8b-instant`) |
| `MAX_UPLOAD_MB` | `20` | Maximum PDF size |
| `MAX_DOCUMENTS` | `20` | Documents kept in memory; oldest are evicted first |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `5000` | Port |

Chunk size, overlap and top-k are constants at the top of `server.py`.

## API Reference

### `POST /api/upload`
Uploads and indexes a PDF. `multipart/form-data` with field `file`.

```json
{ "session_id": "9f1c…", "filename": "handbook.pdf", "pages": 36, "chunks": 142 }
```

Errors: `400` invalid/encrypted PDF · `413` too large · `422` no extractable text (scanned PDF).

### `POST /api/ask`

```json
// request
{ "session_id": "9f1c…", "question": "What is the minimum attendance?" }

// response
{
  "answer": "A student needs at least 75% aggregate attendance…",
  "sources": [ { "id": 41, "text": "…" } ]
}
```

Errors: `400` empty/too-long question · `404` unknown session · `503` missing API key · `500` upstream failure.

### `DELETE /api/document/<session_id>`
Discards a document from memory.

### `GET /api/health`
Returns `{ "status": "ok", "documents": <count> }`.

## Command-Line Pipeline

The original scripts still work independently of the web app:

```bash
python pdf_index.py     # reads document.pdf, writes faiss_index/index.faiss + chunks.pkl
python rag_engine.py    # interactive Q&A in the terminal (type "exit" to quit)
python chunks.py        # dump chunks.pkl to chunks.json for inspection
python vectors.py       # print index size, dimension and a sample vector
```

> ⚠️ `rag_engine.py` contains a placeholder `YOUR_API_KEY`. Do **not** paste a real key into source files that you commit — read it from an environment variable instead. Also make sure the model configured there is a chat-capable Groq model; classifier models such as *Prompt Guard* cannot generate answers.

## Design Notes & Limitations

- **Text-based PDFs only.** Scanned documents have no extractable text and are rejected with a clear message; run OCR (e.g. `ocrmypdf`) first.
- **In-memory sessions.** Indexes live in RAM and disappear on restart. This keeps the app simple and private, but it is not a multi-user production datastore.
- **Fixed-size chunking** can split a sentence or table across chunks. Tables and multi-column layouts may extract imperfectly.
- **Top-3 retrieval** means answers to very broad questions may be incomplete.
- **No authentication.** Run it locally or behind your own auth/reverse proxy before exposing it publicly.
- Uploaded documents are sent (as retrieved snippets) to the Groq API to generate answers; do not upload confidential files unless that is acceptable for your use case.

## Roadmap

- [ ] Streaming responses
- [ ] Multi-document chat
- [ ] Sentence/section-aware chunking and re-ranking
- [ ] Page-number citations
- [ ] OCR fallback for scanned PDFs
- [ ] Persistent index storage
- [ ] Docker image
- [ ] Conversation memory

## Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-idea`
3. Commit your changes: `git commit -m "Add amazing idea"`
4. Push the branch: `git push origin feature/amazing-idea`
5. Open a Pull Request

Please keep changes focused and describe the motivation in your PR.

## License

Distributed under the MIT License. Add a `LICENSE` file with your name and year before publishing.

---

<div align="center">
Built with Flask, FAISS, sentence-transformers and Groq.
</div>
