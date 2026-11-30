#!/usr/bin/env python3
"""v0.2.1: p-rich Quỳnh Anh sentences (Wikipedia VI shard 0, CC BY-SA) respelled by the G2P, spoken by VieNeu v3 Turbo."""
import argparse, json, re, sys, time, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from tiny_voca_vi.g2p import normalize_text, phonemize
from v02_prepare_voice import BOT_PHRASES, VI_ALLOWED_RE

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=1.1)
ap.add_argument("--cap", type=int, default=12, help="max sentences per p-word (variety)")
ap.add_argument("--out-dir", type=Path, default=ROOT / "data/v021_quynh_anh_p")
ap.add_argument("--texts-only", action="store_true")
a = ap.parse_args()
(a.out_dir / "wav_24k").mkdir(parents=True, exist_ok=True)
pf = pq.ParquetFile(hf_hub_download("wikimedia/wikipedia", "20231101.vi/train-00000-of-00004.parquet", repo_type="dataset"))
used, out, seen = Counter(), [], set()
need = int(a.hours * 3600 / 4.5)
for batch in pf.iter_batches(batch_size=512, columns=["text"]):
    for art in batch.column("text").to_pylist():
        if not art or len(art) < 600:
            continue
        for raw in re.split(r"(?<=[.!?])\s+|\n", art):
            s = re.sub(r"\([^)]*\)", "", unicodedata.normalize("NFC", raw.strip()))
            s = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s+", " ", s.replace("–", "—"))).strip()
            if not s.endswith((".", "?", "!")) or not VI_ALLOWED_RE.match(s) or any(b in s.lower() for b in BOT_PHRASES) or not 6 <= len(s.split()) <= 22:
                continue
            if re.search(r"\b[A-Z]{2,}\b", s):
                continue
            n = normalize_text(s)
            ws = [w for w in re.findall(r"[a-zà-ỹ]+", n.lower()) if w[0] == "p" and not w.startswith("ph")]
            if not ws or n in seen or len(phonemize(n).phoneme_ids) > 150 or len(n.split()) > 28:
                continue
            if min(used[w] for w in ws) >= a.cap:
                continue
            seen.add(n); out.append(n); used.update(ws)
    if len(out) >= need:
        break
pw = [w for s in out for w in re.findall(r"[a-zà-ỹ]+", s.lower()) if w[0] == "p" and not w.startswith("ph")]
print(f"{len(out)} sentences, {len(pw)} p-syllables, {len(set(pw))} distinct, with comma {sum(',' in s for s in out)}")
print(Counter(pw).most_common(25)); print("\n".join(out[:6]))
(a.out_dir / "texts.json").write_text(json.dumps(out, ensure_ascii=False))
if a.texts_only:
    sys.exit()
from vieneu import Vieneu
tts = Vieneu(); sr = getattr(tts, "sample_rate", 48000)
tot, t0 = 0.0, time.time()
with (a.out_dir / "raw_manifest.jsonl").open("w") as f:
    for i, t in enumerate(out):
        if tot > a.hours * 3600:
            break
        try:
            w = np.asarray(tts.infer(t, voice="Quỳnh Anh", apply_watermark=False), dtype=np.float32).squeeze()
        except Exception as e:
            print("skip", i, e); continue
        w = resample_poly(w, 1, sr // 24000).astype(np.float32)
        if not 1.0 < len(w) / 24000 < 13 or np.sqrt(np.mean(w ** 2)) < 0.005:
            continue
        w *= min(1, 0.95 / np.abs(w).max()); p = a.out_dir / "wav_24k" / f"qap_{i:05d}.wav"; sf.write(p, w, 24000)
        tot += len(w) / 24000
        f.write(json.dumps({"id": p.stem, "text": t, "wav": str(p), "duration_sec": round(len(w) / 24000, 3)}, ensure_ascii=False) + "\n"); f.flush()
        if i % 100 == 0:
            print(f"{i} {tot/3600:.2f}h {time.time()-t0:.0f}s", flush=True)
print("GEN DONE", tot / 3600)
