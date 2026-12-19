"""Shared settings for the whole project. Change values here, not inside the scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

# Load .env (holds GROQ_API_KEY). The file is created by the user, never shared.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

# ---------------- Data and chunking ----------------
DOCS_FILE = RAW / "docs.en.json"
QUERY_FILES = [RAW / f"query_{i}.en.json" for i in (1, 2, 3, 4)]
CHUNK_SETTINGS = {"80": (80, 15), "120": (120, 15)}   # words, overlap words
FINAL_CHUNK = "120"                                   # chosen setting (see results/chunking.json)
NEAR_DUP_THRESHOLD = 0.9                              # MinHash Jaccard threshold

# ---------------- Embedding models ----------------
EMBED_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",   # faculty suggestion, main model
    "bge": "BAAI/bge-small-en-v1.5",                       # second model for comparison (bonus)
}
DEFAULT_MODEL = "minilm"

# ---------------- FAISS ----------------
INDEX_TYPES = ["flat", "ivf", "pq", "ivfpq", "hnsw"]
DEFAULT_INDEX = "hnsw"
IVF_NLIST = 80          # about sqrt(6351) rounded
IVF_NPROBE = 16
PQ_M = 48               # 384 dims / 48 = 8 dims per sub-vector
PQ_BITS = 7             # 2^7 = 128 centroids; 8 bits needs ~10k training vectors, we have 6.3k
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64

# ---------------- LLM (Groq, OpenAI-compatible) ----------------
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 2000

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
