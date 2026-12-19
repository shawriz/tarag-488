# Runs the remaining Bangla v2 answers (7B and 14B) on Kaggle's free 2x T4 GPUs.
# Same settings as lab/lab_run.ps1: DeepSeek-R1 in Ollama, think on, temp 0.6,
# num_predict 2048, num_ctx 8192. Output rows have the same fields as the home file.
# Answers already in lab_generation_bangla_v2_home.jsonl (uploaded with this file) are skipped.
import glob, json, os, queue, subprocess, threading, time, urllib.request

MODELS = ["deepseek-r1:14b", "deepseek-r1:7b"]      # 14B first (slowest part)
OUT = "/kaggle/working/bangla_v2_kaggle.jsonl"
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
pfile = find("lab_prompts_bangla_v2.json")
if not pfile:
    raise SystemExit("lab_prompts_bangla_v2.json not found. Add the dataset with the 3 files (Add Input).")
prompts = json.load(open(pfile, encoding="utf-8-sig"))

done = set()
for f in [find("lab_generation_bangla_v2_home.jsonl"), OUT]:
    if f and os.path.exists(f):
        for line in open(f, encoding="utf-8-sig"):
            line = line.strip().lstrip("﻿")
            if line:
                o = json.loads(line)
                done.add((o["model"], o["method"], o["id"]))
print("Already done (home + earlier Kaggle):", len(done), flush=True)

tasks = queue.Queue()
order = [("deepseek-r1:14b", "bn_bge_m3_v2"), ("deepseek-r1:14b", "bn_ours_v2"),
         ("deepseek-r1:7b", "bn_ours_v2"), ("deepseek-r1:7b", "bn_bge_m3_v2")]
total = 0
for model, method in order:
    for p in prompts:
        if p["method"] == method and (model, method, p["id"]) not in done:
            tasks.put((model, p)); total += 1
print("Answers to make on Kaggle:", total, flush=True)

lock = threading.Lock()
made = [0]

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
               "done_reason": r.get("done_reason")}
        with lock:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            made[0] += 1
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
print(f"\nFINISHED. Made {made[0]} answers, {left} left. Download bangla_v2_kaggle.jsonl from the Output tab.", flush=True)
