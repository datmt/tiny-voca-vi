#!/usr/bin/env python3
"""Spike B0-DirectSF: Best-of-both-worlds ~150k-param Direct-Bin Source-Filter head.
- Keeps pitch-locked pulse_train(f0) -> ZERO 'large hall' phase reverb (unlike Vocos).
- Replaces 32-coeff noise cepstrum & 80-coeff harmonic cepstrum with direct per-bin STFT
  filtering (257 bins @ 512-pt harmonic + 129 bins @ 256-pt / 64-hop noise for crisp r/s/t)
  -> eliminates cepstral bottleneck on r/s fricatives AND drops cepstrum matmuls!"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_voca.losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss
from tiny_voca.model import Stack, filtered, length_mask, pulse_train
from tiny_voca.train import crops
from spike_b0_oracle_dsp import OracleConfig, extract_tone, make_crop_batch, norm_cer


class DirectBinSourceFilter(nn.Module):
    """~150k-param pitch-locked source-filter with direct STFT bin responses (no cepstral bottleneck)."""

    def __init__(self, c: OracleConfig):
        super().__init__()
        self.c = c
        self.h_fft, self.h_hop = 512, 128        # 21.3 ms window, 2 sub-frames per 256-hop
        self.n_fft, self.n_hop = 256, 64         # 10.7 ms window, 4 sub-frames per 256-hop (crisp r/s/t!)
        self.h_bins = self.h_fft // 2 + 1        # 257
        self.n_bins = self.n_fft // 2 + 1        # 129
        self.h_steps = c.hop // self.h_hop       # 2
        self.n_steps = c.hop // self.n_hop       # 4

        # Direct per-bin harmonic log-mag + phase + 2 sub-frame gains
        self.harmonic = nn.Linear(c.channels, self.h_bins * 2 + self.h_steps)
        # Direct per-bin noise log-mag + 4 sub-frame gains (crisp sibilant envelopes!)
        self.noise = nn.Linear(c.channels, self.n_bins + self.n_steps)

        # Initialize quiet and spectrally flat
        nn.init.zeros_(self.harmonic.weight)
        nn.init.zeros_(self.harmonic.bias)
        self.harmonic.bias.data[: self.h_bins] = -2.0
        nn.init.zeros_(self.noise.weight)
        nn.init.zeros_(self.noise.bias)
        self.noise.bias.data[: self.n_bins] = -3.0

        self.register_buffer("h_win", torch.hann_window(self.h_fft), persistent=False)
        self.register_buffer("n_win", torch.hann_window(self.n_fft), persistent=False)

    @staticmethod
    def _take(values, index):
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source, response, fft, hop, window):
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, : source.shape[-1]]

    def forward(self, hidden, f0, lengths, noise=None, phase=None):
        c = self.c
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]

            # Harmonic branch: interpolated direct 257-bin log-mag & phase + sub-frame gain
            h = self.harmonic(hidden)
            h_mag_raw = h[..., : self.h_bins]
            h_phs_raw = h[..., self.h_bins : 2 * self.h_bins]
            h_gain_raw = h[..., 2 * self.h_bins :]
            sub_h = self._subframes(frames, lengths, self.h_steps)
            here_h = sub_h // self.h_steps
            next_h = torch.minimum((sub_h + 1) // self.h_steps, last)
            h_mag = 0.5 * (self._take(h_mag_raw, here_h) + self._take(h_mag_raw, next_h))
            h_phs = 0.5 * (self._take(h_phs_raw, here_h) + self._take(h_phs_raw, next_h))
            h_gain = h_gain_raw.flatten(1).gather(1, sub_h)[..., None]
            h_resp = torch.polar(torch.exp((h_mag + h_gain).clamp(-14.0, 5.0)), h_phs)

            # Noise branch: direct 129-bin log-mag + 4 sub-frame gains (zero phase; white noise is random phase)
            n = self.noise(hidden)
            n_mag_raw = n[..., : self.n_bins]
            n_gain_raw = n[..., self.n_bins :]
            sub_n = self._subframes(frames, lengths, self.n_steps)
            n_mag = self._take(n_mag_raw, sub_n // self.n_steps)
            n_gain = n_gain_raw.flatten(1).gather(1, sub_n)[..., None]
            n_resp = torch.polar(torch.exp((n_mag + n_gain).clamp(-14.0, 5.0)), torch.zeros_like(n_mag))

            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            wave = (
                self._shape(pulses, h_resp, self.h_fft, self.h_hop, self.h_win)
                + self._shape(noise * audible, n_resp, self.n_fft, self.n_hop, self.n_win)
            )
            return wave * audible


class OracleDirectSF(nn.Module):
    def __init__(self, c: OracleConfig, layers: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(c.n_mels + 3, c.channels)
        self.stack = Stack(c, layers)
        self.vocoder = DirectBinSourceFilter(c)

    def forward(self, features, f0, lengths, noise=None, phase=None):
        mask = length_mask(lengths, features.shape[1])
        h = self.stack(self.in_proj(features) * mask[..., None], mask)
        return self.vocoder(h, f0, lengths, noise=noise, phase=phase)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b0_mai_anh/oracle_features_cache.pt"))
    parser.add_argument("--eval-report", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/report.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_b0_direct_sf"))
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--gan-start", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    c = OracleConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cached = torch.load(args.cache, weights_only=False)
    train_ds, eval_feats = cached["train"], cached["eval"]
    eval_items = json.loads(args.eval_report.read_text(encoding="utf-8"))["items"]

    model = OracleDirectSF(c, layers=4).to(device)
    head_params = sum(p.numel() for p in model.vocoder.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    print(f"OracleDirectSF ready: total={total_params:,} (DirectBinSourceFilter head={head_params:,} params)")

    spectral = SpectralLoss(c.sample_rate).to(device)
    critics = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(0.8, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    t0 = time.perf_counter()
    scale_val = 1.0
    model.train()
    for step in range(1, args.steps + 1):
        feats, f0, wave_gt, lengths = make_crop_batch(train_ds, args.batch_size, args.crop_frames, c.hop, device)
        phase = 2 * math.pi * torch.rand(args.batch_size, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wave_pred = model(feats, f0, lengths, phase=phase)
        stft_l, mel_l = spectral(wave_pred, wave_gt, lengths * c.hop)
        recon = 2.0 * stft_l + 10.0 * mel_l

        d_val = 0.0
        if step >= args.gan_start:
            fake, real, index = crops(wave_pred, wave_gt, lengths * c.hop, 8192, 1)
            critic_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_loss = discriminator_loss(critics(real), critics(fake.detach()))
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 10.0)
            critic_opt.step()
            d_val = float(d_loss.item())

            critics.requires_grad_(False)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        real_f = critics(real)
                    adv, fm = generator_gan_loss(real_f, critics(fake))
                    gan = adv + 30.0 * fm
                gstep = step - args.gan_start + 1
                if gstep == 1 or gstep % 20 == 0:
                    rg = torch.autograd.grad(recon, wave_pred, retain_graph=True)[0].gather(1, index)
                    gg = torch.autograd.grad(gan, wave_pred, retain_graph=True)[0].gather(1, index)
                    ramp = min(1.0, gstep / 600.0)
                    scale_val = float((0.7 * ramp * rg.norm() / gg.norm().clamp_min(1e-12)).clamp(max=2000.0).item())
                loss = recon + scale_val * gan
                loss.backward()
            finally:
                critics.requires_grad_(True)
        else:
            loss = recon
            loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            el = time.perf_counter() - t0
            print(f"  step {step:5d}/{args.steps} | stft={stft_l.item():.4f} mel={mel_l.item():.4f} d={d_val:.3f} | {step/max(el,1e-6):.1f} it/s ({el:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t0
    torch.save({"model": model.state_dict(), "steps": args.steps}, args.out_dir / "oracle_direct_sf.pt")

    model.eval()
    recon_dir = args.out_dir / "recon_wav_24k"
    recon_dir.mkdir(exist_ok=True)
    eval_stft, eval_mel = [], []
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
            sl, ml = spectral(wave_pred, wave_gt, lengths * c.hop)
            eval_stft.append(float(sl.item()))
            eval_mel.append(float(ml.item()))
            w = wave_pred[0].cpu().numpy()
            peak = float(np.max(np.abs(w)))
            if peak > 0.99:
                w = w * (0.99 / peak)
            sf.write(recon_dir / f"{item['id']}.wav", w, c.sample_rate)

    processor = AutoProcessor.from_pretrained(args.asr_model)
    asr = AutoModelForSpeechSeq2Seq.from_pretrained(args.asr_model, dtype=torch.float16).to(device).eval()

    out_items = []
    for item in eval_items:
        w24, _ = sf.read(recon_dir / f"{item['id']}.wav", dtype="float32")
        w16 = resample_poly(w24, 2, 3).astype(np.float32)
        inputs = processor(w16, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            pred_ids = asr.generate(inputs.input_features.to(device=device, dtype=torch.float16), language="vi", task="transcribe", max_new_tokens=128)
        hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        cer = float(jiwer.cer(norm_cer(item["text"]), norm_cer(hyp)))
        rec = {"id": item["id"], "category": item["category"], "text": item["text"], "target_word": item["target_word"], "target_tone": item["target_tone"], "dsf_asr": hyp, "dsf_cer": round(cer, 4)}
        if item["target_word"] is not None:
            hw = norm_cer(hyp).split()
            lw = hw[-1] if hw else ""
            rec["dsf_target_tone"] = extract_tone(lw) if lw else None
            rec["dsf_tone_match"] = rec["dsf_target_tone"] == item["target_tone"]
        out_items.append(rec)

    gen_items = [x for x in out_items if x["category"] == "general"]
    pair_items = [x for x in out_items if x["category"] in ("tone_minimal_pair", "stop_coda_pair")]
    summary = {
        "head_params": head_params,
        "train_sec": round(train_sec, 1),
        "eval_stft_loss": round(float(np.mean(eval_stft)), 4),
        "eval_mel_l1": round(float(np.mean(eval_mel)), 4),
        "dsf_general_cer": round(float(np.mean([x["dsf_cer"] for x in gen_items])), 4),
        "dsf_pair_tone_acc": round(sum(bool(x["dsf_tone_match"]) for x in pair_items) / len(pair_items), 4),
    }
    (args.out_dir / "report.json").write_text(json.dumps({"summary": summary, "items": out_items}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4-way comparison: Original | 25k Cepstral DSP (+GAN) | Vocos-1M (+GAN) | Direct-Bin 125k SF (+GAN)
    rows = []
    for x in out_items:
        rows.append(
            f"<tr><td>{x['id']}</td><td>{x['text']}</td>"
            f"<td><audio controls preload='none' src='../spike_c_mai_anh/wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='../spike_b0_gan/recon_wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='../spike_b0_vocos/recon_wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='recon_wav_24k/{x['id']}.wav'></audio></td></tr>"
        )
    html = (
        "<!doctype html><meta charset='utf-8'><title>Spike B0: Direct-Bin Source-Filter Comparison</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left;font-size:13px}tr:nth-child(even){background:#f9f9f9}</style>"
        "<h1>Spike B0: Original | 25k Cepstral DSP (+GAN) | Vocos-1M (+GAN) | Direct-Bin 125k SF (+GAN)</h1>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Text</th><th>Original</th><th>25k Cepstral DSP (+GAN)</th><th>Vocos-1M (+GAN)</th><th>Direct-Bin 125k SF (+GAN)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (args.out_dir / "index.html").write_text(html, encoding="utf-8")
    print("\n=== SPIKE B0-DIRECT-SF SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
