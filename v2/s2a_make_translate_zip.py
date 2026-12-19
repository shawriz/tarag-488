"""Makes kaggle_v2/v2-translate-input.zip (upload it to Kaggle as a dataset named v2-translate-input).
Contents: docs.zh.json (Chinese records), pest_glossary.json, pesticide_glossary.json, questions_zh.json (Chinese questions only: no gold
ids, no English, no records), translate_v2.py (the same code as in the notebooks).
Run:  python v2/s2a_make_translate_zip.py
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import GLOSSARY, KAGGLE_V2, QUESTIONS_ZH, ROOT


def main():
    need = {"docs.zh.json": ROOT / "data" / "raw" / "docs.zh.json", "pest_glossary.json": GLOSSARY,
            "pesticide_glossary.json": GLOSSARY.parent / "pesticide_glossary.json",
            "questions_zh.json": QUESTIONS_ZH, "translate_v2.py": KAGGLE_V2 / "translate_v2.py"}
    missing = [n for n, p in need.items() if not p.exists()]
    if missing:
        sys.exit(f"Missing: {missing}. Run V2_1 and V2_2 first.")
    z = KAGGLE_V2 / "v2-translate-input.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n, p in need.items():
            f.write(p, n)
    print("Upload this file to Kaggle as a dataset:", z, f"({z.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
