#!/usr/bin/env python3
"""Collect Vietnamese Wikipedia sentences that contain a target word pair (same cleaning as v0.2 collector)."""
import json, re, sys, unicodedata
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v02_prepare_voice import VI_ALLOWED_RE, BOT_PHRASES, is_strict_vi_word
target = sys.argv[1]; shards = [int(x) for x in sys.argv[2].split(",")]; out = Path(sys.argv[3])
files = sorted(f for f in HfApi().list_repo_files("wikimedia/wikipedia", repo_type="dataset") if f.startswith("20231101.vi/") and f.endswith(".parquet"))
found, seen = [], set()
for si in shards:
    pf = pq.ParquetFile(hf_hub_download("wikimedia/wikipedia", files[si % len(files)], repo_type="dataset"))
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        for article in batch.column("text").to_pylist():
            if not article or target not in article.lower(): continue
            for para in article.split("\n"):
                for raw in re.split(r"(?<=[.!?])\s+", para.strip()):
                    s = unicodedata.normalize("NFC", raw.strip()); s = re.sub(r"\([^)]*\)", "", s)
                    s = s.replace("–", "—").replace("…", "."); s = re.sub(r"\s+", " ", s).strip(); s = re.sub(r"\s+([,.;:!?])", r"\1", s)
                    if target not in s.lower() or not s.endswith((".", "?", "!")) or not VI_ALLOWED_RE.match(s): continue
                    if any(b in s.lower() for b in BOT_PHRASES) or not 7 <= len(s.split()) <= 24 or re.search(r"\b[A-Z]{2,}\b", s): continue
                    toks = re.findall(r"[A-Za-zÀ-ỹà-ỹ]+", s)
                    if not toks or not all(is_strict_vi_word(w) for w in toks) or s.lower() in seen: continue
                    seen.add(s.lower()); found.append(s)
    print("shard", si, "total", len(found), flush=True)
out.write_text("".join(json.dumps({"text": s}, ensure_ascii=False) + "\n" for s in found), encoding="utf-8")
