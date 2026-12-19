"""Builds the 4 Kaggle notebooks from the two .py scripts (so notebook and .py never differ):
  translate_v2_SMOKE.ipynb / translate_v2.ipynb / translate_v2_PART1.ipynb / _PART2.ipynb  (vLLM translation)
  generate_v2_SMOKE.ipynb  / generate_v2.ipynb    (Ollama generation, step 4)
Run:  python kaggle_v2/build_notebooks.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

RUNNER = '''import os, subprocess, sys
def run(cmd, env=None):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()
'''

INSTALL_VLLM = '''# Install the newest vLLM (needs Internet ON). Its engine runs on T4 (float16, no bf16).
rc = subprocess.run("pip install -q -U vllm", shell=True).returncode
ver = subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"], capture_output=True, text=True)
print("vllm install exit code", rc, "| vllm version:", (ver.stdout or ver.stderr).strip()[-300:])
if ver.returncode != 0:
    raise SystemExit("vLLM did not install. Check that Internet is On (Session options), then run again.")
'''

RUN_TRANSLATE = '''env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
for model in ["Qwen/Qwen2.5-14B-Instruct-AWQ", "Qwen/Qwen2.5-7B-Instruct"]:
    print("=" * 70, "\\nTRYING MODEL:", model, flush=True)
    rc = run([sys.executable, "/tmp/translate_v2.py", "--model", model] + EXTRA, env=env)
    if rc != 3:          # 3 = model could not be loaded -> try the next one
        break
print("exit code", rc)
'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def main():
    tr = (HERE / "translate_v2.py").read_text(encoding="utf-8")
    gen = (HERE / "kaggle_run_v2.py").read_text(encoding="utf-8")
    variants = [("_SMOKE", '["--smoke", "30", "--speed", "400"]',
                 "SMOKE TEST: 30 records + 30 questions to review, plus one timed batch of 400 + 400 (about 25-40 min)"),
                ("", "[]", "FULL RUN: all 6,042 records + 2,630 questions in one run"),
                ("_PART1", '["--part", "1"]', "PART 1 of 2: all 2,630 questions + the first 3,021 records"),
                ("_PART2", '["--part", "2"]', "PART 2 of 2: the other 3,021 records")]
    for tag, extra, what in variants:
        nb = notebook([
            cell(f"# v2 translation ({what})\nSettings: Accelerator = GPU T4 x2, Internet = On. "
                 "Then Save Version -> Save & Run All (Commit). See README_V2.md.", "markdown"),
            cell(f"EXTRA = {extra}\n" + RUNNER),
            cell(INSTALL_VLLM),
            cell("%%writefile /tmp/translate_v2.py\n" + tr),
            cell(RUN_TRANSLATE),
        ])
        (HERE / f"translate_v2{tag}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for smoke in (True, False):
        tag = "_SMOKE" if smoke else ""
        what = "SMOKE TEST: 2 answers per model + time estimate" if smoke else "FULL RUN: 840 answers"
        nb = notebook([
            cell(f"# v2 generation ({what})\nSettings: Accelerator = GPU T4 x2, Internet = On. "
                 "Then Save Version -> Save & Run All (Commit). See README_V2.md.", "markdown"),
            cell("%%writefile /tmp/kaggle_run_v2.py\n" + gen),
            cell("!python /tmp/kaggle_run_v2.py" + (" --smoke" if smoke else "")),
        ])
        (HERE / f"generate_v2{tag}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Notebooks written to", HERE)


if __name__ == "__main__":
    main()
