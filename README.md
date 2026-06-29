<!-- ================= HEADER ================= -->

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&amp;color=0:0f2027,100:00c6ff&amp;height=200&amp;section=header&amp;text=Rocket%20Enterprise%20RAG%20Assistant&amp;fontSize=32&amp;fontColor=ffffff&amp;animation=fadeIn" width="100%"/>

<img src="https://readme-typing-svg.herokuapp.com?size=22&amp;duration=2800&amp;color=00F7FF&amp;center=true&amp;vCenter=true&amp;width=750&amp;lines=Local-First+RAG+Pipeline+%F0%9F%A7%A0;Powered+by+Ollama+%2B+ChromaDB+%E2%9A%A1;Perplexity-Style+Source+Citations+%F0%9F%93%9A;Zero+Cloud+Dependency+%F0%9F%94%92" />

</div>

A self-hosted, **Perplexity-style** RAG chatbot for *Rocket Software Enterprise Server* (Unix) documentation — ingest a folder of PDFs, ask questions in plain English, and get answers grounded in your docs with clickable, file-grouped citations. Everything runs locally through **Ollama**; no calls to OpenAI/Anthropic/etc. are made by the app itself.

<div align="center">

![Python](https://img.shields.io/badge/Python-00C7B7?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-black?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-111111?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-7C3AED?style=for-the-badge)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)

</div>

---

## 📑 Table of Contents

- [What is this?](#-what-is-this)
- [Features](#-features)
- [Architecture](#%EF%B8%8F-architecture)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [API Reference](#-api-reference)
- [UI Walkthrough](#%EF%B8%8F-ui-walkthrough)
- [How Citations Work](#-how-citations-work)
- [Configuration](#-configuration)
- [Known Limitations](#%EF%B8%8F-known-limitations)
- [Roadmap](#%EF%B8%8F-roadmap)
- [License](#-license)

---

## 🧐 What is this?

A two-file backend (`ingest.py` + `main.py`) and a single-file frontend (`ui.html`) that together form a complete, locally-run RAG stack:

1. **`ingest.py`** walks a folder of PDFs, chunks them, embeds the chunks with a local Ollama embedding model, and stores them in a persisted ChromaDB collection.
2. **`main.py`** spins up a FastAPI server that retrieves relevant chunks for a user's question, feeds them to a local Ollama LLM with a strict "answer only from context" prompt, and returns the answer alongside structured citation data.
3. **`ui.html`** renders a Perplexity-style two-pane chat UI — conversation on the left, sources grouped by source file on the right — with a click-to-expand popup showing the full text of any cited chunk.

No frameworks were used for the frontend — it's vanilla JS + Tailwind (via CDN) + `marked.js` for markdown rendering, served directly by FastAPI.

---

## ✨ Features

- 🧱 **Two-pane Perplexity-style UI** — chat transcript on the left, sources panel grouped by source PDF on the right.
- 🔍 **Inline citation popups** — click any source snippet to open a modal with the full retrieved chunk text.
- 🧠 **Grounded answers** — the system prompt instructs the LLM to *answer strictly using the provided context*, reducing hallucination on out-of-scope questions.
- 🏠 **100% local inference** — both the embedding model and the chat model run through Ollama; nothing leaves your machine.
- 🛡️ **Resilient ingestion** —
  - PDFs are loaded **one file at a time** (not via a single directory-wide call) so you get live progress and a running page count instead of silence until the entire corpus finishes.
  - A single corrupted/unreadable PDF is logged and **skipped**, not allowed to crash the whole run.
  - Chunks are embedded in **configurable batches** (default 50) instead of all at once — sending tens of thousands of chunks to Ollama in a single call can crash the model runner subprocess (surfacing as a generic "connection reset by peer"). If a batch fails, it automatically **retries chunk-by-chunk** so one bad chunk doesn't sacrifice the other 49.
- 🗂️ **Stable, file-grouped citations** — every retrieved chunk gets a short deterministic ID (hash of filename + content) and is grouped by source file in the UI.
- 📝 **Markdown-rendered answers** via `marked.js`.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["📥 Ingestion — ingest.py"]
        A[PDFs in ./input_pdfs] --> B["PyPDFLoader<br/>(one file at a time, with progress logs)"]
        B --> C["RecursiveCharacterTextSplitter<br/>chunk_size=1000, overlap=200"]
        C --> D["OllamaEmbeddings<br/>(EMBEDDING_MODEL)"]
        D --> E[("ChromaDB<br/>./chroma_db")]
    end

    subgraph Serving ["⚡ Serving — main.py"]
        F[User question] --> G["FastAPI POST /chat"]
        G --> H["Retriever<br/>top-k = 6"]
        E -.persisted vectors.-> H
        H --> I["Stuff-Documents Chain<br/>+ 'answer strictly from context' prompt"]
        I --> J["ChatOllama<br/>(LLM_MODEL)"]
        J --> K["answer + citations[] + grouped{}"]
    end

    subgraph UI ["🖥️ UI — ui.html"]
        K --> L["Chat pane<br/>(marked.js renders markdown)"]
        K --> M["Sources pane<br/>(grouped by filename)"]
        M --> N["Citation popup<br/>(full chunk text)"]
    end
```

---

## 📂 Project Structure

```
.
├── main.py            # FastAPI app — builds the RAG chain, exposes /chat, serves ui.html
├── ingest.py           # PDF → chunks → Ollama embeddings → ChromaDB
├── ui.html             # Perplexity-style chat UI (chat pane + sources pane + citation popups)
├── requirements.txt
├── input_pdfs/          # Drop source PDFs here (auto-created on first ingest.py run)
└── chroma_db/           # Persisted Chroma vector store (created by ingest.py)
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally
- The two Ollama models referenced in the code pulled locally (or your own substitutes — see [Configuration](#-configuration)):
  ```bash
  ollama pull embeddinggemma
  ollama pull gemma4
  ```

### 1. Install dependencies

**Using `uv` (recommended):**
```bash
uv venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

**Using plain `pip`:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your documents
Drop your Rocket Software Enterprise Server PDFs into `./input_pdfs/` (the folder is created automatically the first time you run `ingest.py` if it doesn't exist).

### 3. Run ingestion
```bash
python ingest.py
```
You'll see per-file progress, a running page count, and (if anything fails) exactly which files or chunks were skipped and why.

### 4. Start the server
```bash
python main.py
# or: uvicorn main:app --reload --port 8000
```
Then open **http://localhost:8000**.

> ⚠️ Run this from the project root — `main.py` serves `ui.html` by reading it from the current working directory.

---

## 🔌 API Reference

| Method | Path | Body | Response |
|---|---|---|---|
| `GET` | `/` | — | Serves `ui.html` |
| `POST` | `/chat` | `{ "query": "<question>" }` | `{ "answer": str, "citations": [Citation], "grouped": { filename: [Citation] } }` |

**`Citation` shape:**
```json
{
  "id": "8f3a9c1e",
  "file": "enterprise_server_admin_guide.pdf",
  "content": "full text of the retrieved chunk..."
}
```

---

## 🖥️ UI Walkthrough

- **Chat pane** (left) — your messages right-aligned in blue; assistant answers rendered as markdown via `marked.js`.
- **Sources pane** (right) — citations grouped by source PDF, each showing a 120-character preview.
- **Citation popup** — clicking any source preview opens a modal with the chunk's full text (`id` → `CITATIONS` lookup on the frontend, populated fresh from each `/chat` response).
- **Loading state** — input and button disable and the button reads "Thinking..." while waiting on the LLM; there's no streaming, so this is an all-or-nothing wait, not a token-by-token typing effect.

---

## 🧠 How Citations Work

Each retrieved chunk is assigned an ID via:

```python
def cid(text, file):
    return hashlib.md5(f"{file}:{text[:60]}".encode()).hexdigest()[:8]
```

That ID is used both as the dictionary key for full chunk lookup on the frontend and as the grouping key shown in the sources panel — so two different questions that happen to retrieve the same chunk will produce the same citation ID.

---

## 🔧 Configuration

All configuration is via plain constants at the top of each file — no `.env` variables are currently read (despite `main.py` calling `load_dotenv()`):

| File | Constant | Default | Purpose |
|---|---|---|---|
| `ingest.py` | `INPUT_DIR` | `./input_pdfs` | Where source PDFs are read from |
| `ingest.py` | `CHROMA_PATH` | `./chroma_db` | Vector store location |
| `ingest.py` | `EMBEDDING_MODEL` | `embeddinggemma:latest` | Ollama embedding model |
| `ingest.py` | `BATCH_SIZE` | `50` | Chunks embedded per Ollama call |
| `main.py` | `CHROMA_PATH` | `./chroma_db` | Must match `ingest.py` |
| `main.py` | `EMBEDDING_MODEL` | `embeddinggemma:latest` | Must match `ingest.py` |
| `main.py` | `LLM_MODEL` | `gemma4:latest` | Ollama chat model used to generate answers |

If a batch keeps failing even at `BATCH_SIZE = 50`, drop it lower (e.g. 20). Swap the model constants for whatever tags you actually have pulled in `ollama list`.

---

## ⚠️ Known Limitations

- **No hot-reload of the vector store** — `main.py` builds the RAG chain once at startup (`rag = get_chain()`). If you re-run `ingest.py` while the server is up, you need to **restart the server** to see the new documents.
- **No conversation memory** — every question is handled independently by the backend. The chat history you see in the UI is purely visual; it isn't sent back to the LLM on the next turn, so follow-up questions like "what about on AIX?" won't have context from the previous answer.
- **No streaming** — `/chat` blocks until the full answer is generated; the UI shows a static "Thinking..." state rather than streaming tokens.
- **No auth or rate-limiting** — the API is wide open. Fine for local/single-user use, not for deploying as-is on a shared network.
- **Citation IDs can theoretically collide** — the hash is over the filename plus only the **first 60 characters** of a chunk, so two different chunks from the same file with identical openings (rare, but possible with repetitive boilerplate sections in technical manuals) would get the same ID.
- **`langfuse` is in `requirements.txt` but unused** — looks like it was pulled in for future observability/tracing and hasn't been wired into `main.py` or `ingest.py` yet.
- **Run order matters** — `main.py` builds its retriever against `./chroma_db` at import time, so `ingest.py` needs to have been run at least once before starting the server, or you'll be querying an empty/non-existent store.

---

## 🗺️ Roadmap

- [ ] Multi-turn conversation memory
- [ ] Streaming token responses
- [ ] Reload the vector store without restarting the server
- [ ] Upload PDFs directly from the UI instead of via CLI ingestion
- [ ] Basic auth / API key for non-local deployments
- [ ] Support for more source formats beyond PDF

---

## 🤝 Contributing

Issues and PRs welcome — this is an actively evolving local-RAG playground rather than a polished product, so expect some rough edges (see [Known Limitations](#%EF%B8%8F-known-limitations) above).

---

## 📄 License

No license file is included yet. Add a `LICENSE` (MIT is a common default for projects like this) if you plan to make the repo public.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&amp;color=gradient&amp;height=100&amp;section=footer&amp;text=Built%20Local.%20Runs%20Local.&amp;fontSize=24&amp;fontColor=ffffff" width="100%"/>

</div>