# Put the TARAG-488 demo online (Render free tier)

One link opens the chat page; the same link also serves the API (`/docs`, `/answer`, ...).
What runs online: v2 English records (6,029), time-aware retrieval (FAISS HNSW + BM25), answers from Groq
`openai/gpt-oss-20b`, Bangla questions through the "flip" (Bangla -> English -> answer -> Bangla).
No PyTorch: the question is embedded with fastembed (ONNX all-MiniLM-L6-v2). The cross-encoder is off.

## What was checked on the PC (14 Dec 2026)
- ONNX vs our normal retriever, first 50 questions of the v2 test set: the **top-10 was identical for 50/50**
  questions with every method (time_aware, vector, hybrid, bm25), and the query vectors had cosine 1.000
  (`check/onnx_check.json`).
- Local run with Python 3.12.13 and the exact `requirements.txt`: start in 7 s; memory **358 MB after start,
  381 MB peak** after 80 searches, an English answer, a Bangla answer, suggestions and the chat page.
  The target was below 450 MB and Render free gives 512 MB. (Measured on Windows; Linux is usually similar
  or a bit lower.)

## Safe choices made for you
- Keys only in Render's **Environment** settings, never in a file. `.gitignore` keeps `.env` out of GitHub.
- At most **30 questions per hour per visitor** (`MAX_QUESTIONS_PER_HOUR`), so a public link cannot use up
  your Groq key. Searching (`/retrieve`) is not limited, because it does not use Groq.
- Optional password: set `APP_USERNAME` and `APP_PASSWORD` in Render and the page asks for a login.
- Region Singapore (closest to Bangladesh). Python 3.12.13 (the version that was tested).

## Steps

### A. Put the folder on GitHub (private), with GitHub Desktop
1. Open **GitHub Desktop** and sign in (File -> Options -> Accounts) if you are not signed in.
2. **File -> Add local repository...** -> Choose... -> select `D:\Downloads\TARAG_Project_488\deploy` -> Add.
3. It says "This directory does not appear to be a Git repository". Click **create a repository** (the blue link).
   Name: `tarag-488-demo`. Leave the rest. Click **Create repository**.
4. Click **Publish repository** (top bar). Keep **"Keep this code private" ticked**. Click **Publish repository**.
5. Check on github.com that the repository has `app.py`, `render.yaml`, `requirements.txt` and the `data`
   folder (6 files, about 35 MB). There must be **no** `.env` file.

### B. Create the service on Render
6. Go to https://render.com and sign up / log in **with GitHub** (that lets Render see your private repository).
   If Render asks which repositories it may see, choose `tarag-488-demo`.
7. Click **+ New** -> **Web Service** -> pick `tarag-488-demo` -> **Connect**.
8. Fill in (copy exactly):
   - Name: `tarag-488-demo`
   - Region: **Singapore**
   - Branch: `main`
   - Root Directory: leave empty
   - Runtime / Language: **Python 3**
   - Build Command: `pip install -r requirements.txt && python -c "from engine import embedder; embedder()"`
   - Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1`
   - Instance Type: **Free**
9. Scroll to **Environment Variables** -> **Add Environment Variable**, add these one by one:

   | Key | Value |
   |---|---|
   | `GROQ_API_KEY` | your Groq key (the same as in the project's `.env` file) |
   | `PYTHON_VERSION` | `3.12.13` |
   | `LLM_MODEL` | `openai/gpt-oss-20b` |
   | `MAX_QUESTIONS_PER_HOUR` | `30` |
   | `OMP_NUM_THREADS` | `1` |
   | `MALLOC_ARENA_MAX` | `2` |

   (Optional login: also add `APP_USERNAME` and `APP_PASSWORD`.)
10. Under **Advanced**, set **Health Check Path** to `/health`.
11. Click **Deploy Web Service**. The first build takes about 5-10 minutes. Wait for **"Live"** (green).
    (Shortcut instead of steps 7-10: **+ New -> Blueprint** -> pick the repository. It reads `render.yaml`
    and only asks you for `GROQ_API_KEY`.)

### C. Test it
12. Open the link at the top of the Render page (like `https://tarag-488-demo.onrender.com`).
    - Ask: `How can banana crown rot be managed after harvesting?` -> an answer with record IDs like `[1_1]`
      and a table of 5 records.
    - Ask in Bangla: `জুনের মাঝামাঝি ধানের বাদামি গাছফড়িং দমনে কী করব?` -> a Bangla answer.
13. Add `/health` to the link: it must show `"api_key_set": true`. If `false`, the key is missing (step 9).
14. Add `/docs` to the link to see and try the API.

## Good to know
- **Free tier sleeps** after 15 minutes without visitors. The next visit takes about 1 minute to wake up.
  Open the link a few minutes before a demo.
- To change something later: edit the files, then in GitHub Desktop write a summary, **Commit to main**,
  **Push origin**. Render rebuilds by itself.
- If the Groq daily limit is reached, the page shows "LLM call failed" but still shows the retrieved records.
- Data: the v2 English translation (`data/` made by `build_data.py` from `artifacts_v2/` and
  `data/v2/processed/`). To rebuild it on the PC: `.venv\Scripts\python.exe deploy\build_data.py`.
- The Bangla pest-name list (`data/pest_lexicon.json`) was made with the v1 English names. The Bangla question
  is still translated to English first, so this only affects the extra pest-name hint; if a Bangla answer
  misses the pest, ask the question in English.
- Check again after changing the search code: on the PC run
  `.venv\Scripts\python.exe deploy\check_onnx_top10.py --make-reference`, then run
  `python check_onnx_top10.py` inside an environment with `requirements.txt` installed.
- The memory check (`381 MB`) covers one visitor at a time. The page lets 2 questions run at once and queues
  the rest, which keeps memory steady.
