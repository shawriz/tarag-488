# v2 English generation on Kaggle's free 2x T4 GPUs (copy of kaggle/kaggle_run.py, Bangla v2 run, with
# only the work list changed). Same settings as lab/lab_run.ps1 and the v1 lab run: DeepSeek-R1 in Ollama,
# think on, temperature 0.6, num_predict 2048, num_ctx 8192, top-10 records, same prompt templates.
# Work: lab_prompts_v2.json = 80 questions x naive_rag / time_aware / tarag_official + 40 x direct
# = 280 prompts x 3 models = 840 answers; 14B, then 7B, then 1.5B (stopping early keeps the most important part).
# Resumable: answers already in /kaggle/working or in an earlier output added as input are skipped.
#   python kaggle_run_v2.py            full run   -> /kaggle/working/lab_generation_v2_kaggle.jsonl
#   python kaggle_run_v2.py --smoke    2 answers per model -> lab_generation_v2_smoke.jsonl + time estimate
import glob, json, os, queue, subprocess, sys, threading, time, urllib.request

SMOKE = "--smoke" in sys.argv
MODELS = ["deepseek-r1:14b", "deepseek-r1:7b", "deepseek-r1:1.5b"]      # 14B first (slowest, most important)
METHODS = ["naive_rag", "time_aware", "tarag_official", "direct"]
OUT = "/kaggle/working/" + ("lab_generation_v2_smoke.jsonl" if SMOKE else "lab_generation_v2_kaggle.jsonl")
TIMEOUT = 1200            # seconds per answer
STOP_AFTER_H = 11.0       # Kaggle kills a session at 12 h; stop taking new work at 11 h
T0 = time.time()

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

# ---------- 1. install Ollama ----------
if subprocess.run("which ollama", shell=True).returncode != 0:
    sh("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null")
    sh("curl -fsSL https://ollama.com/install.sh | sh")

# ---------- 2. one Ollama server per GPU ----------
env_base = dict(os.environ, OLLAMA_MODELS="/tmp/ollama_models", OLLAMA_KEEP_ALIVE="30m")
ports = []
ngpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
print("GPUs found:", ngpu, flush=True)
if ngpu == 0:
    raise SystemExit("No GPU! In the right panel set Accelerator = GPU T4 x2, then run again.")
for g in range(min(ngpu, 2)):
    port = 11434 + g
    env = dict(env_base, CUDA_VISIBLE_DEVICES=str(g), OLLAMA_HOST=f"127.0.0.1:{port}")
    subprocess.Popen("ollama serve", shell=True, env=env,
                     stdout=open(f"/tmp/ollama_{g}.log", "w"), stderr=subprocess.STDOUT)
    ports.append(port)

def api(port, path, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

for port in ports:
    for _ in range(60):
        try:
            api(port, "/api/tags"); break
        except Exception:
            time.sleep(2)
print("Ollama servers ready on ports", ports, flush=True)

# ---------- 3. download models (shared folder, once) ----------
for m in MODELS:
    sh(f"OLLAMA_HOST=127.0.0.1:{ports[0]} OLLAMA_MODELS=/tmp/ollama_models ollama pull {m}")

# ---------- 4. work list ----------
pfile = find("lab_prompts_v2.json")
if not pfile:
    raise SystemExit("lab_prompts_v2.json not found. Add the dataset v2-generation-input (Add Input).")
prompts = json.load(open(pfile, encoding="utf-8-sig"))

def rows(path):
    out = []
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip().lstrip("﻿")
        if line:
            out.append(json.loads(line))
    return out

done = set()
earlier = [] if SMOKE else glob.glob("/kaggle/input/**/lab_generation_v2*.jsonl", recursive=True)
for f in earlier + [OUT]:
    if os.path.exists(f):
        rs = rows(f)
        if f != OUT:                         # copy an earlier run's answers into this run's output
            have = {(o["model"], o["method"], o["id"]) for o in rows(OUT)} if os.path.exists(OUT) else set()
            with open(OUT, "a", encoding="utf-8") as fh:
                for o in rs:
                    if (o["model"], o["method"], o["id"]) not in have:
                        fh.write(json.dumps(o, ensure_ascii=False) + "\n")
        done |= {(o["model"], o["method"], o["id"]) for o in rs}
print("Already done (earlier runs):", len(done), flush=True)

tasks = queue.Queue()
total = 0
for model in MODELS:
    if SMOKE:          # 2 answers per model: one naive_rag and one time_aware, different time categories
        pick = [next(p for p in prompts if p["method"] == "naive_rag" and p["time_category"] == 1),
                next(p for p in prompts if p["method"] == "time_aware" and p["time_category"] == 3)]
        for p in pick:
            tasks.put((model, p)); total += 1
        continue
    for method in METHODS:
        for p in prompts:
            if p["method"] == method and (model, method, p["id"]) not in done:
                tasks.put((model, p)); total += 1
print("Answers to make on Kaggle:", total, flush=True)

lock = threading.Lock()
made = [0]
secs_by_model = {}

def worker(port):
    while True:
        if (time.time() - T0) / 3600 > STOP_AFTER_H:
            print(f"[port {port}] 11 h reached, stopping (run again later to continue).", flush=True); return
        try:
            model, p = tasks.get_nowait()
        except queue.Empty:
            return
        body = {"model": model, "messages": p["messages"], "stream": False, "think": True,
                "options": {"temperature": 0.6, "num_predict": 2048, "num_ctx": 8192}}
        r = None
        for attempt in (1, 2):
            t = time.time()
            try:
                r = api(port, "/api/chat", body, timeout=TIMEOUT); break
            except Exception as e:
                print(f"  error {model} {p['method']} {p['id']} (try {attempt}): {e}", flush=True)
        if r is None:
            continue
        msg = r.get("message", {})
        rec = {"model": model, "method": p["method"], "id": p["id"],
               "answer": msg.get("content", ""),
               "thinking_chars": len(msg.get("thinking") or ""),
               "seconds": round(time.time() - t, 1),
               "eval_tokens": r.get("eval_count"),
               "done_reason": r.get("done_reason"),
               "data_version": "v2"}
        with lock:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            made[0] += 1
            secs_by_model.setdefault(model, []).append(rec["seconds"])
            mins = round((time.time() - T0) / 60, 1)
            print(f"{model:18} {p['method']:14} {p['id']}  {rec['seconds']:6}s  (total {mins} min, done {made[0]}/{total})", flush=True)

def heartbeat():
    # Every 2 min: show GPU use, so we can see the work is really on the GPU.
    while any(th.is_alive() for th in threads):
        time.sleep(120)
        gpu = subprocess.run("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader",
                             shell=True, capture_output=True, text=True).stdout.strip().replace("\n", " | ")
        log = subprocess.run("grep -ho 'offloaded [0-9]*/[0-9]* layers to GPU' /tmp/ollama_*.log | tail -2",
                             shell=True, capture_output=True, text=True).stdout.strip().replace("\n", " | ")
        print(f"  [still working {round((time.time()-T0)/60,1)} min] GPU: {gpu}  {log}", flush=True)

threads = [threading.Thread(target=worker, args=(port,)) for port in ports]
for th in threads: th.start()
threading.Thread(target=heartbeat, daemon=True).start()
for th in threads: th.join()
left = tasks.qsize()
print(f"\nFINISHED. Made {made[0]} answers, {left} left. Download {os.path.basename(OUT)} from the Output tab.", flush=True)

if SMOKE:   # time estimate for the full run (the first answer of each model includes loading it)
    per_model = sum(1 for p in prompts if p["method"] in METHODS)
    est = {}
    for m, s in secs_by_model.items():
        avg = sum(s) / len(s)
        est[m] = {"seconds_per_answer_smoke": round(avg, 1), "answers_full": per_model,
                  "hours_full_on_2_gpus": round(avg * per_model / max(1, len(ports)) / 3600, 2)}
    est["total_hours_full"] = round(sum(v["hours_full_on_2_gpus"] for v in est.values() if isinstance(v, dict)), 2)
    json.dump(est, open("/kaggle/working/smoke_time_estimate.json", "w"), indent=1)
    print("TIME ESTIMATE FOR THE FULL RUN:", json.dumps(est, indent=1), flush=True)
