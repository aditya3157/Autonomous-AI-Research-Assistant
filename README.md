# Autonomous AI Research Assistant

An end-to-end **AI & ML Research Platform** built with **LangGraph**, **Google Gemini**, **Tavily**, **arXiv**, **Semantic Scholar**, **SentenceTransformers**, **DeBERTa-v3 NLI**, **PostgreSQL (`pgvector`) in Docker**, **FastAPI**, and **Streamlit**.

## Core Features
1. **Automatic Subtask Decomposition:** Breaks a research objective into 3–5 searchable subtasks.
2. **Multi-Source Retrieval:** Searches web articles (Tavily), preprints (arXiv), and scholarly papers (Semantic Scholar).
3. **Structured Extraction & Vector Storage:** Extracts atomic factual claims and stores 384-d embeddings in PostgreSQL `pgvector` with an HNSW index.
4. **ML Cross-Verification:** Queries semantically similar claims across independent sources and scores them with `cross-encoder/nli-deberta-v3-small`.
5. **Contradiction Detection:** Flags conflicting claims across sources and explains the discrepancy.
6. **Cited Markdown Reports:** Produces detailed reports with numbered inline `[1]`, `[2]` citations.
7. **Human-in-the-Loop (HITL):** Uses LangGraph `interrupt()` + `PostgresSaver` so you can approve/edit subtasks and request report revisions persistently.

## Quick Start

1. **Add API keys in `.env`:**
   - `GOOGLE_API_KEY`: [Google AI Studio](https://aistudio.google.com/app/apikey)
   - `TAVILY_API_KEY`: [Tavily Dashboard](https://app.tavily.com)
   - `HF_TOKEN` *(optional)*: [Hugging Face Tokens](https://huggingface.co/settings/tokens)
   - `SEMANTIC_SCHOLAR_API_KEY` *(optional)*: [Semantic Scholar API](https://www.semanticscholar.org/product/api)

2. **Start PostgreSQL + `pgvector` in Docker (port `5433`):**
   ```powershell
   docker compose up -d
   ```

3. **Start the FastAPI backend (Terminal 1):**
   ```powershell
   .\venv\Scripts\Activate.ps1
   uvicorn app.main:app --reload --port 8000
   ```

4. **Start the Streamlit UI (Terminal 2):**
   ```powershell
   .\venv\Scripts\Activate.ps1
   streamlit run ui/streamlit_app.py
   ```
