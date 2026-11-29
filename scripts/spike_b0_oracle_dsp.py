#!/usr/bin/env python3
"""Spike B0 (Part 3): Train ONLY tiny-voca's 25,862-param SourceFilter DSP head
(oracle copy-synthesis from ground-truth mel + FCPE F0 + voicing + energy) on Mai Anh audio,
then evaluate held-out ngã/nặng minimal pairs with PhoWhisper + side-by-side listening page."""

import argparse
import json
import math
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
import torchfcpe
from scipy.signal import resample_poly
from torch import nn
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
from tiny_voca.losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss
from tiny_voca.model import SourceFilter, Stack, length_mask


@dataclass(frozen=True)
class OracleConfig:
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    dropout: float = 0.05
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    pitch_reference_hz: float = 200.0


class OracleDSPModel(nn.Module):
    """Maps ground-truth [log_mel(80), log_f0(1), voiced(1), log_rms(1)] -> 192 -> 25.8k SourceFilter."""

    def __init__(self, c: OracleConfig, layers: int = 2):
        super().__init__()
        self.config = c
        self.in_proj = nn.Linear(c.n_mels + 3, c.channels)
        self.stack = Stack(c, layers)
        self.vocoder = SourceFilter(c)

    def forward(self, features: torch.Tensor, f0: torch.Tensor, lengths: torch.Tensor, noise=None, phase=None):
        mask = length_mask(lengths, features.shape[1])
        h = self.stack(self.in_proj(features) * mask[..., None], mask)
        return self.vocoder(h, f0, lengths, noise=noise, phase=phase)


def extract_features_for_wav(wav_path: Path, spectral: SpectralLoss, fcpe, device: str, c: OracleConfig):
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(-1)
    assert sr == c.sample_rate, f"Expected {c.sample_rate}, got {sr}"
    frames = math.ceil(len(wav) / c.hop)
    wav_pad = np.pad(wav, (0, frames * c.hop - len(wav))).astype(np.float32)

    # Exact tiny-voca Slaney log-mel on GPU
    wave_t = torch.from_numpy(wav_pad).unsqueeze(0).to(device)
    with torch.inference_mode():
        log_mel = spectral.log_mel(wave_t)[0].transpose(0, 1)[:frames].cpu()  # [T, 80]

    # FCPE F0 (raw voiced flag + interpolated continuous F0 for oscillator)
    wav_16k = resample_poly(wav_pad, 2, 3).astype(np.float32)
    audio_16k = torch.from_numpy(wav_16k).unsqueeze(0).unsqueeze(-1).to(device)
    with torch.inference_mode():
        f0_raw = fcpe.infer(
            audio_16k, sr=16000, decoder_mode="local_argmax", threshold=0.006,
            f0_min=c.f0_min, f0_max=c.f0_max, interp_uv=False, output_interp_target_length=frames,
        ).squeeze().cpu().numpy()
        f0_interp = fcpe.infer(
            audio_16k, sr=16000, decoder_mode="local_argmax", threshold=0.006,
            f0_min=c.f0_min, f0_max=c.f0_max, interp_uv=True, output_interp_target_length=frames,
        ).squeeze().cpu().numpy()

    f0_raw = np.atleast_1d(f0_raw)[:frames].astype(np.float32)
    f0_interp = np.clip(np.atleast_1d(f0_interp)[:frames].astype(np.float32), c.f0_min, c.f0_max)
    voiced = (f0_raw > 1.0).astype(np.float32)
    log_f0 = np.log(np.maximum(f0_interp, 1.0) / c.pitch_reference_hz).astype(np.float32)
    rms = librosa.feature.rms(y=wav_pad, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    log_rms = np.log(np.maximum(rms, 1e-5)).astype(np.float32)

    # Normalized input features [T, 83]
    mel_norm = (log_mel - (-5.0)) / 5.0
    rms_norm = (torch.from_numpy(log_rms) - (-4.0)) / 2.0
    feats = torch.cat([
        mel_norm,
        torch.from_numpy(log_f0).unsqueeze(-1),
        torch.from_numpy(voiced).unsqueeze(-1),
        rms_norm.unsqueeze(-1),
    ], dim=-1).float()  # [T, 83]

    return {
        "wave": torch.from_numpy(wav_pad),
        "feats": feats,
        "f0": torch.from_numpy(f0_interp),
        "frames": frames,
    }


def make_crop_batch(dataset: list[dict], batch_size: int, crop_frames: int, hop: int, device: str):
    items = random.choices(dataset, k=batch_size)
    max_f = min(crop_frames, max(x["frames"] for x in items))
    feats = torch.zeros(batch_size, max_f, 83, dtype=torch.float32)
    f0 = torch.full((batch_size, max_f), 200.0, dtype=torch.float32)
    wave = torch.zeros(batch_size, max_f * hop, dtype=torch.float32)
    lengths = torch.zeros(batch_size, dtype=torch.long)

    for i, item in enumerate(items):
        T = item["frames"]
        if T > max_f:
            s = random.randint(0, T - max_f)
            L = max_f
        else:
            s = 0
            L = T
        feats[i, :L] = item["feats"][s : s + L]
        f0[i, :L] = item["f0"][s : s + L]
        wave[i, : L * hop] = item["wave"][s * hop : (s + L) * hop]
        lengths[i] = L

    return feats.to(device), f0.to(device), wave.to(device), lengths.to(device)


def extract_tone(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word.lower())
    if "\u0300" in nfd: return "huyền"
    if "\u0301" in nfd: return "sắc"
    if "\u0309" in nfd: return "hỏi"
    if "\u0303" in nfd: return "ngã"
    if "\u0323" in nfd: return "nặng"
    return "ngang"


def norm_cer(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b0_mai_anh/train.jsonl"))
    parser.add_argument("--eval-report", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/report.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_b0"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gan-start", type=int, default=999999, help="Step to enable GAN (default: off)")
    parser.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    c = OracleConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    spectral = SpectralLoss(c.sample_rate).to(device)
    cache_path = args.train_manifest.parent / "oracle_features_cache.pt"
    eval_data = json.loads(args.eval_report.read_text(encoding="utf-8"))
    eval_items = eval_data["items"]

    if cache_path.exists():
        print(f"Loading cached features from {cache_path}...")
        cached = torch.load(cache_path, weights_only=False)
        train_ds, eval_feats = cached["train"], cached["eval"]
    else:
        print("Extracting log-mel + FCPE F0 + RMS features on GB10 GPU...")
        t0 = time.perf_counter()
        fcpe = torchfcpe.spawn_bundled_infer_model(device=device)
        train_rows = [json.loads(l) for l in args.train_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        train_ds = []
        for idx, row in enumerate(train_rows):
            feat = extract_features_for_wav(Path(row["wav"]), spectral, fcpe, device, c)
            feat["id"] = row["id"]
            train_ds.append(feat)
            if (idx + 1) % 100 == 0:
                print(f"  extracted {idx+1}/{len(train_rows)} train clips ({time.perf_counter()-t0:.1f}s)", flush=True)
        eval_feats = {}
        for item in eval_items:
            eval_feats[item["id"]] = extract_features_for_wav(Path(item["wav_24k"]), spectral, fcpe, device, c)
        torch.save({"train": train_ds, "eval": eval_feats}, cache_path)
        print(f"Feature extraction done in {time.perf_counter()-t0:.1f}s ({len(train_ds)} train, {len(eval_feats)} eval)")
        del fcpe
        torch.cuda.empty_cache()

    model = OracleDSPModel(c, layers=2).to(device)
    dsp_params = sum(p.numel() for p in model.vocoder.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    print(f"OracleDSPModel ready: total={total_params:,} params (SourceFilter DSP head={dsp_params:,} params)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    critics = None
    critic_opt = None
    if args.gan_start < args.steps:
        critics = Discriminators().to(device)
        critic_opt = torch.optim.AdamW(critics.parameters(), lr=args.lr, betas=(0.8, 0.99))

    print(f"\nTraining for {args.steps} steps (batch={args.batch_size}, crop={args.crop_frames} frames, gan_start={args.gan_start})...")
    t_train = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        feats, f0, wave_gt, lengths = make_crop_batch(train_ds, args.batch_size, args.crop_frames, c.hop, device)
        phase = 2 * math.pi * torch.rand(args.batch_size, device=device)
        opt.zero_grad(set_to_none=True)
        wave_pred = model(feats, f0, lengths, phase=phase)
        stft_loss, mel_loss = spectral(wave_pred, wave_gt, lengths * c.hop)
        recon = 2.0 * stft_loss + 10.0 * mel_loss

        d_loss_val = 0.0
        if critics is not None and step >= args.gan_start:
            min_s = int(lengths.min().item()) * c.hop
            crop_s = min(16384, min_s)
            starts = torch.randint(0, max(1, min_s - crop_s + 1), (args.batch_size,), device=device)
            idx_t = starts[:, None] + torch.arange(crop_s, device=device)[None]
            fake_c = wave_pred.gather(1, idx_t)
            real_c = wave_gt.gather(1, idx_t)
            critic_opt.zero_grad(set_to_none=True)
            d_loss = discriminator_loss(critics(real_c), critics(fake_c.detach()))
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 10.0)
            critic_opt.step()
            d_loss_val = float(d_loss.item())

            critics.requires_grad_(False)
            with torch.no_grad():
                real_feats = critics(real_c)
            adv, fm = generator_gan_loss(real_feats, critics(fake_c))
            gan = adv + 2.0 * fm
            loss = recon + 0.2 * gan
            loss.backward()
            critics.requires_grad_(True)
        else:
            loss = recon
            loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == 1:
            elapsed = time.perf_counter() - t_train
            sps = step / max(elapsed, 1e-6)
            extra = f" d={d_loss_val:.3f}" if critics is not None and step >= args.gan_start else ""
            print(f"  step {step:5d}/{args.steps} | stft={stft_loss.item():.4f} mel={mel_loss.item():.4f} total={loss.item():.4f}{extra} | {sps:.1f} it/s ({elapsed:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t_train
    print(f"Training finished in {train_sec:.1f}s")
    ckpt_path = args.out_dir / "oracle_dsp.pt"
    torch.save({"model": model.state_dict(), "config": c.__dict__, "steps": args.steps}, ckpt_path)

    # Reconstruct held-out 68 Mai Anh eval clips
    model.eval()
    recon_dir = args.out_dir / "recon_wav_24k"
    recon_dir.mkdir(exist_ok=True)
    eval_stft_vals, eval_mel_vals = [], []
    with torch.inference_mode():
        for item in eval_items:
            ef = eval_feats[item["id"]]
            feats = ef["feats"].unsqueeze(0).to(device)
            f0 = ef["f0"].unsqueeze(0).to(device)
            lengths = torch.tensor([ef["frames"]], dtype=torch.long, device=device)
            wave_gt = ef["wave"].unsqueeze(0).to(device)
            gen = torch.Generator().manual_seed(42)
            noise = torch.randn(1, ef["frames"] * c.hop, generator=gen).to(device)
            wave_pred = model(feats, f0, lengths, noise=noise)
            stft_l, mel_l = spectral(wave_pred, wave_gt, lengths * c.hop)
            eval_stft_vals.append(float(stft_l.item()))
            eval_mel_vals.append(float(mel_l.item()))
            w = wave_pred[0].cpu().numpy()
            peak = float(np.max(np.abs(w)))
            if peak > 0.99:
                w = w * (0.99 / peak)
            sf.write(recon_dir / f"{item['id']}.wav", w, c.sample_rate)

    print(f"Held-out 68 clips spectral metrics: STFT={np.mean(eval_stft_vals):.4f}, log-mel L1={np.mean(eval_mel_vals):.4f}")

    # Score reconstructed clips with PhoWhisper-medium
    print(f"\nScoring 68 oracle reconstructions with {args.asr_model}...")
    processor = AutoProcessor.from_pretrained(args.asr_model)
    asr = AutoModelForSpeechSeq2Seq.from_pretrained(args.asr_model, dtype=torch.float16).to(device).eval()

    out_items = []
    for item in eval_items:
        recon_path = recon_dir / f"{item['id']}.wav"
        w24, _ = sf.read(recon_path, dtype="float32")
        w16 = resample_poly(w24, 2, 3).astype(np.float32)
        inputs = processor(w16, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            pred_ids = asr.generate(inputs.input_features.to(device=device, dtype=torch.float16), language="vi", task="transcribe", max_new_tokens=128)
        hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        cer = float(jiwer.cer(norm_cer(item["text"]), norm_cer(hyp)))
        rec = {
            "id": item["id"],
            "category": item["category"],
            "text": item["text"],
            "target_word": item["target_word"],
            "target_tone": item["target_tone"],
            "orig_asr": item["asr_text"],
            "orig_cer": item["cer"],
            "orig_tone_match": item.get("tone_match"),
            "recon_asr": hyp,
            "recon_cer": round(cer, 4),
        }
        if item["target_word"] is not None:
            hw = norm_cer(hyp).split()
            lw = hw[-1] if hw else ""
            rec["recon_target_word"] = lw
            rec["recon_target_tone"] = extract_tone(lw) if lw else None
            rec["recon_tone_match"] = rec["recon_target_tone"] == item["target_tone"]
            rec["recon_word_match"] = lw == norm_cer(item["target_word"])
        out_items.append(rec)

    gen_items = [x for x in out_items if x["category"] == "general"]
    pair_items = [x for x in out_items if x["category"] in ("tone_minimal_pair", "stop_coda_pair")]
    tone_names = ["ngang", "huyền", "sắc", "hỏi", "ngã", "nặng"]
    per_tone = {}
    for t in tone_names:
        sub = [x for x in pair_items if x["target_tone"] == t]
        per_tone[t] = {
            "n": len(sub),
            "orig_tone_acc": round(sum(bool(x["orig_tone_match"]) for x in sub) / len(sub), 4),
            "recon_tone_acc": round(sum(bool(x["recon_tone_match"]) for x in sub) / len(sub), 4),
        }

    summary = {
        "steps": args.steps,
        "gan_enabled": args.gan_start < args.steps,
        "train_clips": len(train_ds),
        "train_sec": round(train_sec, 1),
        "dsp_head_params": dsp_params,
        "eval_stft_loss": round(float(np.mean(eval_stft_vals)), 4),
        "eval_mel_l1": round(float(np.mean(eval_mel_vals)), 4),
        "orig_general_cer": round(float(np.mean([x["orig_cer"] for x in gen_items])), 4),
        "recon_general_cer": round(float(np.mean([x["recon_cer"] for x in gen_items])), 4),
        "delta_general_cer": round(float(np.mean([x["recon_cer"] for x in gen_items]) - np.mean([x["orig_cer"] for x in gen_items])), 4),
        "orig_pair_tone_acc": round(sum(bool(x["orig_tone_match"]) for x in pair_items) / len(pair_items), 4),
        "recon_pair_tone_acc": round(sum(bool(x["recon_tone_match"]) for x in pair_items) / len(pair_items), 4),
        "per_tone": per_tone,
    }

    (args.out_dir / "report.json").write_text(json.dumps({"summary": summary, "items": out_items}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Side-by-side HTML listening page
    rows = []
    for x in out_items:
        tone_cell = ""
        if x["target_word"]:
            o_ok = "OK" if x["orig_tone_match"] else "ERR"
            r_ok = "OK" if x["recon_tone_match"] else f"ERR({x['recon_target_tone']})"
            tone_cell = f"orig:{o_ok} / dsp:{r_ok}"
        orig_rel = f"../spike_c_mai_anh/wav_24k/{x['id']}.wav"
        recon_rel = f"recon_wav_24k/{x['id']}.wav"
        rows.append(
            f"<tr><td>{x['id']}</td><td>{x['text']}</td><td>{x['recon_asr']}</td>"
            f"<td>{x['recon_cer']:.3f}</td><td>{tone_cell}</td>"
            f"<td><audio controls preload='none' src='{orig_rel}'></audio></td>"
            f"<td><audio controls preload='none' src='{recon_rel}'></audio></td></tr>"
        )
    html = (
        "<!doctype html><meta charset='utf-8'><title>Spike B0: Oracle 25k DSP Copy-Synthesis</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left;font-size:13px}tr:nth-child(even){background:#f9f9f9}</style>"
        "<h1>Spike B0: Original Mai Anh vs. Oracle 25.8k SourceFilter DSP Copy-Synthesis</h1>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Text</th><th>DSP PhoWhisper</th><th>DSP CER</th><th>Tone</th><th>Original Mai Anh</th><th>Oracle 25k DSP</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (args.out_dir / "index.html").write_text(html, encoding="utf-8")
    print("\n=== SPIKE B0 ORACLE DSP SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
