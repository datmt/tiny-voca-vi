#!/usr/bin/env python3
"""Spike B0 (Part 1): Audit F0 extractors (torchfcpe vs librosa.pyin) on Mai Anh's
glottalized ngã and nặng clips before training oracle copy-synthesis."""

import json
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchfcpe


def extract_fcpe(model, wav_24k: np.ndarray, device: str, hop: int = 256):
    # torchfcpe expects 16 kHz input, hop_size=160 (10ms) or exact matched hop
    wav_16k = librosa.resample(wav_24k, orig_sr=24000, target_sr=16000)
    target_frames = int(np.ceil(len(wav_24k) / hop))
    audio_t = torch.from_numpy(wav_16k).float().unsqueeze(0).unsqueeze(-1).to(device)
    with torch.inference_mode():
        f0 = model.infer(
            audio_t,
            sr=16000,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=50.0,
            f0_max=600.0,
            interp_uv=False,
            output_interp_target_length=target_frames,
        )
    f0_np = f0.squeeze().cpu().numpy()
    voiced = f0_np > 1.0
    return f0_np, voiced


def extract_pyin(wav_24k: np.ndarray, hop: int = 256):
    target_frames = int(np.ceil(len(wav_24k) / hop))
    padded = np.pad(wav_24k, (0, max(0, target_frames * hop - len(wav_24k))))
    f0, voiced, _ = librosa.pyin(
        padded, fmin=50.0, fmax=600.0, sr=24000, frame_length=1024, hop_length=hop, center=True, pad_mode="constant"
    )
    f0 = np.nan_to_num(f0[:target_frames], nan=0.0)
    voiced = voiced[:target_frames].astype(bool)
    return f0, voiced


def tail_stats(f0: np.ndarray, voiced: np.ndarray, wav_24k: np.ndarray, hop: int = 256):
    """Focus on the final ~0.6s of the carrier sentence where the target minimal-pair word sits."""
    rms = librosa.feature.rms(y=wav_24k, frame_length=1024, hop_length=hop)[0]
    n = min(len(f0), len(rms))
    f0, voiced, rms = f0[:n], voiced[:n], rms[:n]
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    active = np.flatnonzero(db > np.percentile(db, 95) - 30)
    if len(active) == 0:
        return {}
    end = active[-1] + 1
    start = max(0, end - 55)  # ~0.58s window covering final word
    seg_f0 = f0[start:end]
    seg_v = voiced[start:end]
    vf0 = seg_f0[seg_v]
    # Count voiced->unvoiced->voiced interior breaks (glottalization signature)
    breaks = 0
    in_voiced = False
    had_gap = False
    for v in seg_v:
        if v:
            if had_gap:
                breaks += 1
                had_gap = False
            in_voiced = True
        elif in_voiced:
            had_gap = True
    # Check octave jumps (> 7 semitones between adjacent voiced frames)
    jumps = 0
    if len(vf0) > 1:
        st = np.abs(12 * np.log2(np.maximum(vf0[1:], 1.0) / np.maximum(vf0[:-1], 1.0)))
        jumps = int((st > 7.0).sum())
    return {
        "voiced_frac": round(float(seg_v.mean()), 3),
        "f0_min": round(float(vf0.min()), 1) if len(vf0) else 0.0,
        "f0_med": round(float(np.median(vf0)), 1) if len(vf0) else 0.0,
        "f0_max": round(float(vf0.max()), 1) if len(vf0) else 0.0,
        "v_breaks": breaks,
        "octave_jumps": jumps,
    }


def main():
    wav_dir = Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/wav_24k")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fcpe_model = torchfcpe.spawn_bundled_infer_model(device=device)

    clips = sorted(list(wav_dir.glob("tone_00[0-5]_ma_*.wav")) + list(wav_dir.glob("tone_00[6-9]_ba_*.wav")) +
                   list(wav_dir.glob("tone_01[0-1]_ba_*.wav")) + list(wav_dir.glob("stop_*_mát.wav")) +
                   list(wav_dir.glob("stop_*_mạt.wav")) + list(wav_dir.glob("stop_*_sách.wav")) +
                   list(wav_dir.glob("stop_*_sạch.wav")))

    t_fcpe = 0.0
    t_pyin = 0.0
    print(f"Auditing {len(clips)} Mai Anh minimal-pair clips (FCPE on {device} vs pyin on CPU):\n")
    print(f"{'Clip':24s} | {'FCPE (v%, min-med-max Hz, brk, jmp)':38s} | {'PYIN (v%, min-med-max Hz, brk, jmp)'}")
    print("-" * 108)
    out = []
    for p in clips:
        wav, sr = sf.read(p, dtype="float32")
        assert sr == 24000
        t0 = time.perf_counter()
        f_fcpe, v_fcpe = extract_fcpe(fcpe_model, wav, device)
        t_fcpe += time.perf_counter() - t0
        t0 = time.perf_counter()
        f_pyin, v_pyin = extract_pyin(wav)
        t_pyin += time.perf_counter() - t0
        sf_stats = tail_stats(f_fcpe, v_fcpe, wav)
        sp_stats = tail_stats(f_pyin, v_pyin, wav)
        f_str = f"{sf_stats['voiced_frac']*100:4.0f}% {sf_stats['f0_min']:5.0f}-{sf_stats['f0_med']:3.0f}-{sf_stats['f0_max']:3.0f}Hz b={sf_stats['v_breaks']} j={sf_stats['octave_jumps']}"
        p_str = f"{sp_stats['voiced_frac']*100:4.0f}% {sp_stats['f0_min']:5.0f}-{sp_stats['f0_med']:3.0f}-{sp_stats['f0_max']:3.0f}Hz b={sp_stats['v_breaks']} j={sp_stats['octave_jumps']}"
        print(f"{p.stem:24s} | {f_str:38s} | {p_str}")
        out.append({"clip": p.stem, "fcpe": sf_stats, "pyin": sp_stats})

    print(f"\nTotal time for {len(clips)} clips: FCPE={t_fcpe:.2f}s ({t_fcpe/len(clips)*1000:.1f}ms/clip) vs PYIN={t_pyin:.2f}s ({t_pyin/len(clips)*1000:.1f}ms/clip)")
    out_path = Path("/home/dat/data/code/viii/artifacts/spike_b0/f0_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
