#!/usr/bin/env python3
"""Spike B1 Data Pipeline:
1. Pull clean, properly punctuated Northern Vietnamese sentences from wikimedia/wikipedia (20231101.vi, CC BY-SA 4.0).
2. Reuse existing 45m Mai Anh clips + synthesize up to 5.0h total with VieNeu-TTS v3 Turbo (Apache-2.0, apply_watermark=False).
3. Run offline CTC forced alignment (facebook/wav2vec2-lv-60-espeak-cv-ft, Apache-2.0) + automated bad-pause filter
   + GPU log-mel & torchfcpe F0 extraction.
4. Save ready-to-train aligned dataset shards."""

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchfcpe
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
from tiny_voca.losses import SpectralLoss
from tiny_voca_vi.align import AlignConfig, VietnameseCTCAligner
from tiny_voca_vi.g2p import phonemize

VI_ALLOWED_RE = re.compile(r"^[A-Za-zÀ-ỹà-ỹ\s,\.;:\?\!—]+$")


def collect_wiki_sentences(target_count: int = 5000, exclude_lower: set[str] | None = None) -> list[str]:
    """Download 1 parquet shard of wikimedia/wikipedia 20231101.vi (CC BY-SA 4.0) and extract clean punctuated sentences."""
    api = HfApi()
    files = [f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset") if f.startswith("20231101.vi/") and f.endswith(".parquet")]
    if not files:
        raise RuntimeError("Could not find 20231101.vi parquet files")
    shard = files[0]
    print(f"Downloading Wikipedia VI shard: {shard} (CC BY-SA 4.0)...")
    local_pq = hf_hub_download("wikimedia/wikipedia", shard, repo_type="dataset")
    pf = pq.ParquetFile(local_pq)

    seen = set(exclude_lower or set())
    sentences: list[str] = []
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        for article in batch.column("text").to_pylist():
            if not article:
                continue
            for para in article.split("\n"):
                para = para.strip()
                if not para or len(para) < 40:
                    continue
                for raw in re.split(r"(?<=[.!?])\s+", para):
                    s = unicodedata.normalize("NFC", raw.strip())
                    s = re.sub(r"\([^)]*\)", "", s)
                    s = s.replace("–", "—").replace("…", ".")
                    s = re.sub(r"\s+", " ", s).strip()
                    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
                    if not s.endswith((".", "?", "!")):
                        continue
                    if not VI_ALLOWED_RE.match(s):
                        continue
                    words = s.split()
                    if not (6 <= len(words) <= 24):
                        continue
                    if re.search(r"\b[A-Z]{2,}\b", s):
                        continue
                    # Require high Vietnamese diacritic density to avoid English/French quotes
                    diac = sum(1 for ch in s if ord(ch) > 127)
                    if diac < max(4, int(len(words) * 0.55)):
                        continue
                    key = s.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    sentences.append(s)
                    if len(sentences) >= target_count:
                        return sentences
    return sentences


def extract_acoustics(wav_24k: np.ndarray, frames: int, spectral: SpectralLoss, fcpe, device: str):
    hop = 256
    wav_pad = np.pad(wav_24k, (0, frames * hop - len(wav_24k))).astype(np.float32)
    wave_t = torch.from_numpy(wav_pad).unsqueeze(0).to(device)
    with torch.inference_mode():
        log_mel = spectral.log_mel(wave_t)[0].transpose(0, 1)[:frames].cpu().half()  # [T, 80] fp16 storage

    wav_16k = resample_poly(wav_pad, 2, 3).astype(np.float32)
    audio_16k = torch.from_numpy(wav_16k).unsqueeze(0).unsqueeze(-1).to(device)
    with torch.inference_mode():
        f0_raw = fcpe.infer(
            audio_16k, sr=16000, decoder_mode="local_argmax", threshold=0.006,
            f0_min=50.0, f0_max=600.0, interp_uv=False, output_interp_target_length=frames,
        ).squeeze().cpu().numpy()
        f0_interp = fcpe.infer(
            audio_16k, sr=16000, decoder_mode="local_argmax", threshold=0.006,
            f0_min=50.0, f0_max=600.0, interp_uv=True, output_interp_target_length=frames,
        ).squeeze().cpu().numpy()

    f0_raw = np.atleast_1d(f0_raw)[:frames].astype(np.float32)
    f0_interp = np.clip(np.atleast_1d(f0_interp)[:frames].astype(np.float32), 50.0, 600.0)
    voiced = (f0_raw > 1.0).astype(np.float32)
    log_f0 = np.log(np.maximum(f0_interp, 1.0) / 200.0).astype(np.float32)
    rms = librosa.feature.rms(y=wav_pad, frame_length=1024, hop_length=hop, center=True, pad_mode="constant")[0, :frames]
    log_rms = np.log(np.maximum(rms, 1e-5)).astype(np.float32)
    prosody = np.stack((log_f0, voiced, (log_rms - (-4.0)) / 2.0), axis=-1).astype(np.float32)
    return {
        "wave_int16": (np.clip(wav_pad, -1.0, 1.0) * 32767.0).astype(np.int16),
        "mel_fp16": log_mel,
        "prosody": torch.from_numpy(prosody),
        "f0": torch.from_numpy(f0_interp),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="Mai Anh")
    parser.add_argument("--target-hours", type=float, default=5.0)
    parser.add_argument("--seed-manifest", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b0_mai_anh/train.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b1_mai_anh_5h"))
    parser.add_argument("--skip-gen", action="store_true", help="Skip TTS generation and only align/extract existing manifest")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wav_24k"
    wav_dir.mkdir(exist_ok=True)
    manifest_path = args.out_dir / "raw_manifest.jsonl"

    # Seed from Spike B0 manifest if raw_manifest doesn't exist yet
    existing_rows = []
    if manifest_path.exists():
        existing_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    elif args.seed_manifest.exists():
        existing_rows = [json.loads(l) for l in args.seed_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        with manifest_path.open("w", encoding="utf-8") as mf:
            for r in existing_rows:
                mf.write(json.dumps(r, ensure_ascii=False) + "\n")

    done_ids = {r["id"] for r in existing_rows}
    seen_texts = {r["text"].lower() for r in existing_rows}
    total_sec = sum(r["duration_sec"] for r in existing_rows)
    target_sec = args.target_hours * 3600.0
    print(f"Starting manifest: {len(existing_rows)} clips, {total_sec/3600:.2f}h / target {args.target_hours:.2f}h")

    if not args.skip_gen and total_sec < target_sec:
        needed_sents = int((target_sec - total_sec) / 3.0) + 1200
        sentences = collect_wiki_sentences(target_count=needed_sents, exclude_lower=seen_texts)
        print(f"Collected {len(sentences)} fresh Wikipedia VI sentences.")

        from vieneu import Vieneu
        tts = Vieneu()
        sr = getattr(tts, "sample_rate", 48000)
        _ = tts.infer("Xin chào.", voice=args.voice, apply_watermark=False)

        t0 = time.perf_counter()
        new_clips, new_sec = 0, 0.0
        with manifest_path.open("a", encoding="utf-8") as mf:
            for idx, text in enumerate(sentences):
                if total_sec >= target_sec:
                    break
                cid = f"w5h_{idx:06d}"
                if cid in done_ids:
                    continue
                try:
                    audio = tts.infer(text, voice=args.voice, apply_watermark=False)
                except Exception as e:
                    print(f"  skip {cid}: {e}")
                    continue
                audio = np.asarray(audio, dtype=np.float32).squeeze()
                if audio.size < sr * 1.0 or audio.size > sr * 14.0:
                    continue
                a24 = resample_poly(audio, 1, sr // 24000).astype(np.float32) if sr == 48000 else audio
                peak = float(np.max(np.abs(a24)))
                rms = float(np.sqrt(np.mean(a24 ** 2)))
                if peak > 0.995 or rms < 0.005:
                    continue
                wav_path = wav_dir / f"{cid}.wav"
                sf.write(wav_path, a24, 24000)
                dur = len(a24) / 24000.0
                row = {
                    "id": cid, "text": text, "wav": str(wav_path),
                    "duration_sec": round(dur, 3), "peak": round(peak, 4), "rms": round(rms, 5),
                    "voice": args.voice, "source": "wikimedia/wikipedia:20231101.vi",
                }
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                existing_rows.append(row)
                total_sec += dur
                new_sec += dur
                new_clips += 1
                if new_clips % 200 == 0:
                    el = time.perf_counter() - t0
                    print(f"  [gen +{new_clips:4d}] total={total_sec/3600:.2f}h/{args.target_hours:.2f}h | el={el/60:.1f}m | RTF={el/max(new_sec,1e-6):.3f}", flush=True)
        del tts
        torch.cuda.empty_cache()
        print(f"Generation complete: {len(existing_rows)} clips ({total_sec/3600:.2f}h)")

    # Stage 2: Offline CTC Forced Alignment + Bad-Pause Filter + Acoustic Feature Extraction
    print(f"\nRunning CTC alignment + bad-pause filter + acoustic feature extraction on {len(existing_rows)} clips...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    aligner = VietnameseCTCAligner(device=device, cfg=AlignConfig())
    spectral = SpectralLoss(24000).to(device)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=device)

    t1 = time.perf_counter()
    accepted = []
    stats = {"total": len(existing_rows), "aligned_ok": 0, "align_fail": 0, "bad_sp_pause_dropped": 0, "too_long_tokens": 0}
    for idx, row in enumerate(existing_rows):
        utt = phonemize(row["text"])
        if len(utt.phoneme_ids) > 256:
            stats["too_long_tokens"] += 1
            continue
        wav, sr = sf.read(row["wav"], dtype="float32")
        if sr != 24000:
            continue
        try:
            durations, info = aligner.align_utterance(wav, utt)
        except Exception:
            stats["align_fail"] += 1
            continue
        if info["has_bad_sp_pause"]:
            stats["bad_sp_pause_dropped"] += 1
            continue
        if info["frames"] < 40 or info["frames"] > 1400:
            continue
        ac = extract_acoustics(wav, info["frames"], spectral, fcpe, device)
        accepted.append({
            "id": row["id"],
            "text": row["text"],
            "phoneme_ids": torch.tensor(utt.phoneme_ids, dtype=torch.int16),
            "tone_ids": torch.tensor(utt.tone_ids, dtype=torch.int8),
            "syl_pos": torch.tensor(utt.syl_pos, dtype=torch.int8),
            "durations": torch.tensor(durations, dtype=torch.int16),
            "frames": info["frames"],
            "duration_sec": row["duration_sec"],
            **ac,
        })
        stats["aligned_ok"] += 1
        if (idx + 1) % 250 == 0:
            el = time.perf_counter() - t1
            print(f"  [prep {idx+1:4d}/{len(existing_rows)}] ok={stats['aligned_ok']} bad_pause={stats['bad_sp_pause_dropped']} fail={stats['align_fail']} ({el:.1f}s)", flush=True)

    # Deterministic 97% train / 3% val split
    rng = np.random.default_rng(20261129)
    perm = rng.permutation(len(accepted))
    n_val = max(64, int(len(accepted) * 0.03))
    val_items = [accepted[i] for i in perm[:n_val]]
    train_items = [accepted[i] for i in perm[n_val:]]

    train_hours = sum(x["duration_sec"] for x in train_items) / 3600.0
    val_hours = sum(x["duration_sec"] for x in val_items) / 3600.0
    stats.update({"train_clips": len(train_items), "train_hours": round(train_hours, 3), "val_clips": len(val_items), "val_hours": round(val_hours, 3)})

    torch.save(train_items, args.out_dir / "train_aligned.pt")
    torch.save(val_items, args.out_dir / "val_aligned.pt")
    (args.out_dir / "prep_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== SPIKE B1 DATA PREP SUMMARY ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
