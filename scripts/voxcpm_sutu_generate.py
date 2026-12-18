#!/usr/bin/env python3
"""Synthesize both voices with VoxCPM2 (runs inside the voxcpm-demo image). Resumable."""

import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from voxcpm import VoxCPM

DATA = Path("/home/dat/data/code/viii/data")
HOURS = float(os.environ.get("HOURS", "5.2"))  # a little over 5 h, to allow for flagged clips
LIMIT = int(os.environ.get("LIMIT", "0"))  # clips per voice, for a pilot run
VOICES = {"sutu_male1": "male-1", "sutu_female2": "female-2"}
REFERENCE_TEXT = Path("/voices/reference.txt").read_text(encoding="utf-8").strip()

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
rate = model.tts_model.sample_rate
assert rate == 48000

state = {}
for voice in VOICES:
    out = DATA / f"voxcpm_{voice}"
    (out / "wav_24k").mkdir(parents=True, exist_ok=True)
    manifest = out / "generated.jsonl"
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines()] if manifest.exists() else []
    done = {r["id"] for r in rows}
    todo = [json.loads(l) for l in (DATA / f"voxcpm_text/{voice}.jsonl").read_text(encoding="utf-8").splitlines()]
    state[voice] = {"out": out, "manifest": manifest, "seconds": sum(r["duration_sec"] for r in rows),
                    "count": len(rows), "todo": iter([t for t in todo if t["id"] not in done])}

active, made, t0 = list(VOICES), 0, time.time()
while active:
    for voice in list(active):  # alternate, so both voices progress together
        s = state[voice]
        item = next(s["todo"], None)
        if item is None or s["seconds"] >= HOURS * 3600 or (LIMIT and s["count"] >= LIMIT):
            active.remove(voice)
            continue
        seed = int(item["id"].rsplit("_", 1)[1]) + 1000
        reference = f"/voices/{VOICES[voice]}.wav"
        try:
            torch.manual_seed(seed)
            audio = model.generate(text=item["text"], reference_wav_path=reference, prompt_wav_path=reference,
                                   prompt_text=REFERENCE_TEXT, cfg_value=2.0, inference_timesteps=10)
        except Exception as exc:
            print(f"skip {item['id']}: {exc}", flush=True)
            continue
        audio = resample_poly(np.asarray(audio, dtype=np.float32).squeeze(), 1, 2).astype(np.float32)
        duration = len(audio) / 24000
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if not 1.0 <= duration <= 14.0 or rms < 0.005:
            continue
        peak = float(np.max(np.abs(audio)))
        if peak > 0.95:
            audio, peak = audio * (0.95 / peak), 0.95
        path = s["out"] / "wav_24k" / f"{item['id']}.wav"
        sf.write(path, audio, 24000)
        row = {"id": item["id"], "text": item["text"], "wav": str(path), "duration_sec": round(duration, 3),
               "peak": round(peak, 4), "rms": round(rms, 5), "voice": voice}
        with s["manifest"].open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        s["seconds"] += duration
        s["count"] += 1
        made += 1
        if made % 100 == 0:
            progress = " ".join(f"{v}={x['seconds'] / 3600:.2f}h/{x['count']}" for v, x in state.items())
            print(f"{progress} elapsed={(time.time() - t0) / 3600:.2f}h", flush=True)
print("GENERATION DONE", {v: round(x["seconds"] / 3600, 2) for v, x in state.items()}, flush=True)
