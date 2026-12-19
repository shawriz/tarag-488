# Big lab run (9 Dec): what to do

Three question sets, DeepSeek-R1 in Ollama:
- **TAQA English, 160 questions** x 4 methods: Naive RAG (FAISS), ours (time-aware), official TARAG retrieval, Direct prompt.
- **TAQA Chinese, the same 160 questions** in the original Chinese, over the Chinese records (the paper's own
  language; the English TAQA is a machine translation of it) x 2 methods: Naive RAG (BGE-M3), official TARAG.
- **BanglaTAQA, 124 questions** x 3 setups: English question + our records, Bangla question + the same records,
  Bangla question + BGE-M3 Bangla search.
About 10 hours of 14B and 7B on an RTX A4000 (one long slot plus one short slot). The most important parts run first. You start it and leave.

## Take with you
Only `TARAG_lab_big.zip` (on Google Drive or a pen drive). Optional: `OllamaSetup.exe`.

## In the lab
1. **Check the PC.** Win+R, `cmd`, Enter. Type `nvidia-smi`. It should say RTX A4000.
2. **Ollama.** Type `ollama list`.
   - Three `deepseek-r1` models listed: go to step 3.
   - "not recognized": install Ollama first: https://ollama.com/download/OllamaSetup.exe
   - Models missing: `ollama pull deepseek-r1:14b && ollama pull deepseek-r1:7b && ollama pull deepseek-r1:1.5b`
3. **Unzip** `TARAG_lab_big.zip` (right-click, Extract All), for example in Downloads.
4. **Start.** Open `TARAG_lab_big\lab` and double-click `LAB_run_big.bat`.
   You see "PART 1 of 7", then "Answers to make in this run: 480", then lines like
   `deepseek-r1:14b  naive_rag  T0004  15.2s  (total 0.3 min, done 1/480)`.
5. **After 2 minutes**: Task Manager, Performance, GPU. "Dedicated GPU memory" about 9-10 GB.
6. **Leave it.** Do not log off, do not shut down. Win+L (lock) is fine. The script keeps the PC awake.

## Parts and time (about, if you start at 10:15)
The lab runs 14B and 7B. The 1.5B model runs at home on your own PC (`lab\HOME_5_run_1.5b_all.bat`, overnight).
| Part | What | Time | Ends about |
|---|---|---|---|
| 1 | TAQA English, 14B, 3 RAG methods | 2 h 10 min | 12:25 |
| 2 | TAQA Chinese, 14B, 2 methods | 1 h 40 min | 14:05 |
| 3 | Bangla, 14B, 3 setups | 1 h 45 min | 15:50 |
| 4 | TAQA English, 7B, 3 RAG methods | 1 h 10 min | 17:00 |
| 5 | TAQA Chinese, 7B | 50 min | next slot |
| 6 | Bangla, 7B | 55 min | next slot |
| 7 | TAQA English, Direct prompt, 14B + 7B | 1 h 25 min | next slot |
Parts 5-7 need one more lab slot of about 3 hours: copy the results folder back to the lab PC first
(the 3 files), then double-click `LAB_run_big.bat` again. It skips what is already done.

## Before the lab closes (about 5:15 PM)
1. Press Ctrl+C, then Y (the window closes or asks again; answer Y).
2. Upload the 3 files from `TARAG_lab_big\results` to Google Drive:
   `lab_generation_big.jsonl`, `lab_generation_zh.jsonl` and `lab_generation_bangla.jsonl`.
3. Log out of Google on the lab PC.
4. At home put the files in `D:\Downloads\TARAG_Project_488\results\` and tell Claude "big run done".
   Claude runs `python eval/score_lab_big.py` (and `bangla`, `zh`).

If it stops in the middle: double-click `LAB_run_big.bat` again. Saved answers are skipped.
