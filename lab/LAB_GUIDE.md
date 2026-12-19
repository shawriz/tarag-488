# Lab GPU run: DeepSeek-R1 1.5B / 7B / 14B, like the TARAG paper

Goal: run the paper's three generator sizes with three methods (Direct prompt, Naive RAG,
our time-aware RAG) on 20 questions, on the lab's 16 GB GPU. The lab PC needs **only Ollama
and the models**: no Python, no pip, because all 60 prompts are already made in `lab_prompts.json`.

## Part A. At home (start it and leave the PC)

**A1. Install Ollama.** Go to https://ollama.com/download, click Windows, run `OllamaSetup.exe`,
click Install. Keep the downloaded `OllamaSetup.exe`: copy it to your pen drive for the lab.

**A2. Download the models.** In the project folder, open the `lab` folder and double-click
`HOME_1_download_models.bat`. It downloads about 16 GB. You do not need to watch it.
At the end it prints a list with `deepseek-r1:1.5b`, `deepseek-r1:7b`, `deepseek-r1:14b`.

**A3. Quick test, 2 minutes.** Double-click `lab\HOME_2_quick_test.bat`. It runs the 1.5B model
on 2 questions (your GTX 1050 Ti can run 1.5B). You should see 6 lines like
`deepseek-r1:1.5b   tarag_lite   H01   12.3s`. Then tell Claude "quick test done", so the file
`results\smoke_test.jsonl` can be checked. If it shows red text, send a screenshot.

**A4. Copy to a pen drive or external disk (32 GB or more).**
- The 14B model is one 9 GB file, so the pen drive must be **exFAT or NTFS, not FAT32**
  (FAT32 cannot hold files over 4 GB). To check: right-click the drive, Properties, "File system".
- First close Ollama: right-click the llama icon near the clock, "Quit Ollama".
- Copy these three things to the pen drive:
  1. `OllamaSetup.exe`
  2. the folder `C:\Users\<your name>\.ollama\models` (paste `%USERPROFILE%\.ollama` in the
     File Explorer address bar to open it)
  3. the whole `TARAG_Project_488` folder, **without** the `.venv` folder (it is big and not needed in the lab)

If the lab has fast internet, you can skip A4 and run `HOME_1_download_models.bat` in the lab instead.

## Part B. In the lab (about 1 hour)

**B1. Install Ollama** from the pen drive (`OllamaSetup.exe`). It installs for your user, so it
usually needs no admin password. If it asks for one, call the lab staff.

**B2. Put the models in place.**
1. Quit Ollama (right-click the llama icon near the clock, "Quit Ollama").
2. Paste `%USERPROFILE%\.ollama` in the File Explorer address bar.
3. Copy the `models` folder from the pen drive here. If Windows asks, choose "Replace".
4. Open Ollama again from the Start menu.
5. To check: press Win+R, type `cmd`, press Enter, type `ollama list`, press Enter. The three
   deepseek-r1 models must be listed.

**B3. Run.** Copy the project folder to the lab PC, for example to the Desktop. Open its `lab`
folder and double-click `LAB_run_models.bat`. Keep the window open.
- It runs 1.5B, then 7B, then 14B, about 50 minutes in total.
- Every answer is saved at once. If the time is over, press Ctrl+C. Next time, double-click it
  again and it continues from where it stopped.
- To check the GPU is used: open Task Manager, Performance tab, GPU. "Dedicated GPU memory"
  should go up to 9-10 GB when 14B runs.

**B4. Bring the results back.** Copy `results\lab_generation.jsonl` to the pen drive and put it
in the same `results` folder at home. Then tell Claude "lab run done".

## What the run does (for the report)

| Setting | Value | Why |
|---|---|---|
| Models | deepseek-r1:1.5b, 7b, 14b, Ollama 4-bit (Q4_K_M) | Same sizes as TARAG Table 4. 4-bit makes 14B fit in 16 GB |
| Methods | Direct prompt, Naive RAG (vector top-10), time-aware RAG (top-10) | Same rows as the paper: Direct prompt, Naive RAG, Ours |
| Questions | H01-H20 of our hand-labelled set | Same as the Groq run |
| Temperature | 0.6 | DeepSeek's own advice for R1 models. The paper does not report it |
| Max new tokens | 2,048, context 8,192 | Room for thinking and the answer |
| Metric | F1@10 of pesticide + dosage (eval/score_lab.py) | Paper's end-to-end metric. Matching method is ours, as the paper does not give one |
