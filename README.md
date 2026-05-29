# 🧠 Personal Knowledge Assistant (RAG + Memory)

Conversational document QA built with **LangChain**, **FAISS**, **Ollama**, and **Streamlit** — runs 100% locally, no API keys, no cost. Upload a PDF or TXT file and chat with it; the assistant remembers the last 5 exchanges for natural follow-ups.

## Stack
- Python 3.13 (LangChain 0.3.x is incompatible with 3.14)
- LangChain 0.3.x (`ConversationalRetrievalChain` + `ConversationBufferWindowMemory`)
- FAISS (CPU) for the vector store
- HuggingFace `sentence-transformers/all-MiniLM-L6-v2` embeddings (local, ~90 MB, one-time download)
- Ollama with `qwen2:7b` for the LLM (local)
- Streamlit for the UI

## Prerequisites

1. **Python 3.13** — `brew install python@3.13`
2. **Ollama** — install from https://ollama.com, then:
   ```bash
   ollama pull qwen2:7b
   ollama serve   # usually auto-starts; leave running
   ```
   To use a smaller/faster model, pull e.g. `qwen2:1.5b` or `llama3.2:3b` and change the model name in `qa_chain.py`.

## Setup

```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

No API keys required. The `.env` file is unused with the local stack.

## Run

```bash
streamlit run app.py
```

Open http://localhost:8501, upload a PDF/TXT in the sidebar, click **Process Document**, then chat.

First run downloads the embedding model (~90 MB, one time). LLM inference runs on CPU — `qwen2:7b` is accurate but slow; switch to a smaller model if needed.

## Files
- `document_loader.py` — loads PDF/TXT and splits into 1000-char chunks (200 overlap)
- `vector_store.py` — embeds chunks with HuggingFace and stores in FAISS (`faiss_index/`)
- `qa_chain.py` — builds `ConversationalRetrievalChain` with windowed memory (k=5) over Ollama
- `app.py` — Streamlit UI: upload + chat
