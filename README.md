# TARAG-488: Crop Pest and Disease RAG Assistant (CSE488 Term Project)

A web RAG system that answers crop pest and disease questions from 6,029 records of the TARAG
dataset (Liu et al., 2026). Pipeline: cleaning + duplicate removal -> 120-word chunks ->
MiniLM / BGE embeddings -> FAISS (Flat, IVF, PQ, IVF+PQ, HNSW) -> vector / BM25 / hybrid /
time-aware retrieval -> Groq LLM answer that cites record IDs -> FastAPI backend -> Gradio chat page.

Everything is already built (embeddings, indexes, results). You only need steps 1 to 5.

## Steps on Windows (do them in order)

**Step 1. Check Python.** Open Command Prompt and type `python --version`.
You need Python 3.10, 3.11 or 3.12. If it says "not found", install Python 3.11 from python.org
and tick "Add python.exe to PATH" during install.

**Step 2. Install the libraries.** Double-click `1_setup.bat`. Wait until it says
"Setup finished" (5 to 10 minutes the first time). Then press any key.

**Step 3. Put your Groq key.**
1. In the project folder, copy `.env.example` and rename the copy to `.env`
   (Windows may hide the extension; the file name must be exactly `.env`).
2. Open `.env` with Notepad. After `GROQ_API_KEY=` paste your key (no spaces, no quotes). Save.
   Get a free key at console.groq.com -> API Keys. Never share this file or send it to anyone.

**Step 4. Start the app.**
1. Double-click `2_run_backend.bat`. Wait for `Application startup complete` (first time it
   downloads the embedding model, about 1 minute). Keep the window open.
2. Double-click `3_run_frontend.bat`. The browser opens http://127.0.0.1:7860. Keep this window open too.
3. Type a question and press Ask. Change Method, FAISS index, k or filters on the right side.
   The table under the chat shows the cited records and their similarity scores.
   API documentation for the demo: http://127.0.0.1:8000/docs

**Step 5. RAG vs LLM-only test (for the report).** With the key in `.env`, double-click
`4_run_llm_comparison.bat`. It takes 2 to 4 minutes and makes `results/llm_comparison.json` and
`results/llm_scoring_sheet.csv`. Send these two files back for scoring.

Optional: `5_rebuild_everything_optional.bat` rebuilds all data, embeddings, indexes and
evaluations from the raw files (20 to 30 minutes on CPU). Not needed for the demo.

## Bangla questions and suggestions (added 10 Dec 2026)
- **Bangla flip.** With Language = "Auto", a question written in Bangla goes to `/answer_bangla`:
  Bangla question -> English (Groq gpt-oss-120b, same prompt as setting F2) -> Bangla pest names found in the
  question are added in English (from `data/processed/pest_lexicon.json`) -> normal time-aware search ->
  English answer (normal RAG prompt) -> Bangla answer (gpt-oss-120b; pesticide names, %, doses and record IDs
  stay as written; a check lists any number or record ID that got lost). The page also shows the English
  question, the pest names found and the English answer. Code: `pipeline/bangla.py`.
- **Suggestions (autocomplete).** After 2 letters (English or Bangla), the page shows up to 8 pests from
  the records that match the crop or pest name typed, each with its crop and its most common time.
  Clicking one writes a full question in the box. Endpoint: `/suggest?text=...`.
- **Bangla pest-name list.** `10_make_bangla_lexicon.bat` (once, internet, 20-40 min, resumable). The Bangla
  names are made by LLMs (gpt-oss-120b / gpt-oss-20b / qwen3.8-27b) and were not checked by an agronomist;
  the English name is always shown next to the Bangla one.

## If something goes wrong
- `python is not recognized`: Python is not installed or not in PATH (see step 1).
- Front end says "Is the backend running?": start `2_run_backend.bat` first and wait.
- `No API key`: the `.env` file is missing, misnamed (for example `.env.txt`), or the key is empty.
- `LLM error (RateLimitError)`: the free Groq limit was hit; the script waits and retries by itself.

## Folder map
| Folder / file | What it has |
|---|---|
| `config.py` | all settings (chunk size, index parameters, model names, LLM) |
| `pipeline/prepare_data.py` | cleaning, exact + MinHash-LSH near-duplicate check, chunking (80 and 120 words) |
| `pipeline/embed.py` | MiniLM and BGE embeddings saved as NumPy files |
| `pipeline/build_indexes.py` | builds the 5 FAISS index types |
| `pipeline/retriever.py` | vector, BM25, hybrid (RRF), time-aware, filters, cross-encoder |
| `pipeline/rag.py` | full prompt templates and the Groq call |
| `backend/main.py` | FastAPI: `/health`, `/retrieve`, `/answer`, `/answer_llm_only`, `/answer_bangla`, `/suggest` |
| `pipeline/bangla.py` | Bangla flip (question -> English -> RAG -> Bangla) and the suggestions |
| `bangla/make_pest_lexicon.py` | builds the Bangla pest/crop/time list (`data/processed/pest_lexicon.json`) |
| `frontend/app.py` | Gradio chat page |
| `eval/` | question sets (30 hand-labelled, 600 dev, 2,000 test) and evaluation scripts |
| `results/` | all result files used in the reports |
| `data/raw/` | original TARAG files (docs.en.json and English question files) |

## Data source and license
Records and questions come from the TARAG repository (github.com/lee-hash1/agri_rag), released with
Liu, L., Li, S., Qi, J., Yuan, Z., Yang, P. (2026), Computers and Electronics in Agriculture 248, 111786
(open access, CC BY 4.0). The repository has no separate license file; use was approved by the course
instructor. The data has no personal information.
