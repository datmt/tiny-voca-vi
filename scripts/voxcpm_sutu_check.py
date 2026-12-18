#!/usr/bin/env python3
"""Flag suspect clips. Clean ones go to raw_manifest.jsonl (read by v02_prepare_voice.py),
suspect ones to flagged.jsonl and review.html. Nothing is deleted."""

import difflib
import html
import json
import sys
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoProcessor, WavLMForXVector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v02_prepare_voice import norm_cer
from tiny_voca_vi.align import AlignConfig, VietnameseCTCAligner
from tiny_voca_vi.g2p import normalize_text, phonemize

REFERENCES = Path("/data/code/voxcpm-demo/data")
NAMES = {"sutu_male1": "male-1", "sutu_female2": "female-2"}
device = "cuda"

sv_ex = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
proc = AutoProcessor.from_pretrained("vinai/PhoWhisper-medium")
asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float16).to(device).eval()


def load16k(path):
    wav, rate = sf.read(path, dtype="float32")
    return resample_poly(wav, 16000, rate).astype(np.float32)


def embed(path):
    inputs = sv_ex(load16k(path), sampling_rate=16000, return_tensors="pt").to(device)
    with torch.inference_mode():
        return torch.nn.functional.normalize(sv(**inputs).embeddings, dim=-1)[0]


def words(text):
    return norm_cer(normalize_text(text)).split()


aligner = VietnameseCTCAligner(device=device, cfg=AlignConfig())


def comma_at_pause(text, index):
    """Return text with a comma at the word gap that is symbol `index`, or None."""
    before = phonemize(text).symbols
    parts = text.split(" ")
    for j in range(1, len(parts)):
        candidate = " ".join(parts[:j]) + ", " + " ".join(parts[j:])
        after = phonemize(candidate).symbols
        if len(after) > index and after[index] == "," and after[:index] == before[:index]:
            return candidate
    return None


def mark_pauses(row):
    """Label the pauses the voice really made, so the aligner does not reject the clip."""
    wav = sf.read(row["wav"], dtype="float32")[0]
    text = row["text"]
    for _ in range(3):
        try:
            _, info = aligner.align_utterance(wav, phonemize(text))
        except Exception:
            break
        if not info["has_bad_sp_pause"]:
            break
        new = comma_at_pause(text, info["bad_sp_pauses"][0][0])
        if new is None:
            break
        text = new
    return row if text == row["text"] else {**row, "text": text, "source_text": row["text"]}


for voice in sys.argv[1:]:
    out = ROOT / f"data/voxcpm_{voice}"
    rows = [json.loads(l) for l in (out / "generated.jsonl").read_text(encoding="utf-8").splitlines()]
    reference = embed(REFERENCES / f"voices/{NAMES[voice]}.wav")
    # Calibrate on the 50 lines that were judged by ear.
    known = [float(embed(p) @ reference) for p in sorted((REFERENCES / f"check50/{NAMES[voice]}").glob("*.wav"))]
    threshold = float(np.percentile(known, 2)) - 0.03

    heard = []
    for i in range(0, len(rows), 24):
        batch = [load16k(r["wav"]) for r in rows[i:i + 24]]
        features = proc(batch, sampling_rate=16000, return_tensors="pt").input_features.to(device, torch.float16)
        with torch.inference_mode():
            ids = asr.generate(features, language="vi", task="transcribe")
        heard += proc.batch_decode(ids, skip_special_tokens=True)

    clean, flagged = [], []
    for row, hyp in zip(rows, heard):
        ref_words, hyp_words = words(row["text"]), words(hyp)
        missing = sum(i2 - i1 for op, i1, i2, _, _ in difflib.SequenceMatcher(a=ref_words, b=hyp_words, autojunk=False).get_opcodes() if op == "delete")
        similarity = float(embed(row["wav"]) @ reference)
        speed = len(ref_words) / row["duration_sec"]
        reasons = []
        if missing >= 2 or ref_words.count("linh") > hyp_words.count("linh"):
            reasons.append("missing words")
        if jiwer.cer(" ".join(ref_words), " ".join(hyp_words) or "-") > 0.15:
            reasons.append("transcript differs")
        if not 2.0 <= speed <= 6.5:
            reasons.append("odd length")
        if similarity < threshold:
            reasons.append("voice differs")
        if reasons:
            flagged.append({**row, "reasons": reasons, "heard": hyp.strip(), "similarity": round(similarity, 3)})
        else:
            clean.append(row)

    clean = [mark_pauses(r) for r in clean]
    print(f"[{voice}] commas added at real pauses in {sum('source_text' in r for r in clean)} clips", flush=True)

    for name, items in (("raw_manifest.jsonl", clean), ("flagged.jsonl", flagged)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    cells = "".join(
        f"<p><b>{r['id']}</b> {', '.join(r['reasons'])}<br>{html.escape(r['text'])}<br>"
        f"<i>heard: {html.escape(r['heard'])}</i><br><audio controls preload=none src='wav_24k/{r['id']}.wav'></audio></p>"
        for r in flagged)
    (out / "review.html").write_text(f"<meta charset=utf-8><h1>{voice}: {len(flagged)} flagged</h1>{cells}", encoding="utf-8")
    counts = {k: sum(k in r["reasons"] for r in flagged) for k in ("missing words", "transcript differs", "odd length", "voice differs")}
    print(f"[{voice}] clean={len(clean)} ({sum(r['duration_sec'] for r in clean) / 3600:.2f}h) flagged={len(flagged)} {counts} voice_threshold={threshold:.3f}", flush=True)
