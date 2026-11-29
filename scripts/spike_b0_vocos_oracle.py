#!/usr/bin/env python3
"""Spike B0-Vocos (Fallback Rung #3): Train ~1M Vocos iSTFT head (with fast 5x MPD + 1x MRD GAN)
on the exact same cached oracle features, and emit a 4-way listening page:
Original Mai Anh | 25k DSP (Spectral) | 25k DSP (+ GAN) | Vocos-1M (+ GAN)."""

import argparse
import json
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
from tiny_voca.train import crops
from spike_b0_oracle_dsp import OracleConfig, extract_tone, make_crop_batch, norm_cer


class OracleVocos1M(nn.Module):
    """~1.2M-param ConvNeXt + iSTFT Vocos head (matching our Spike A ONNX fallback)."""

    def __init__(self, c: OracleConfig, dim: int = 256, hidden: int = 512, layers: int = 4):
        super().__init__()
        self.c = c
        self.fft = 1024
        self.hop = c.hop
        self.bins = self.fft // 2 + 1
        self.in_proj = nn.Conv1d(c.n_mels + 3, dim, 7, padding=3)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "dw": nn.Conv1d(dim, dim, 7, padding=3, groups=dim),
                "norm": nn.LayerNorm(dim),
                "pw1": nn.Linear(dim, hidden),
                "pw2": nn.Linear(hidden, dim),
            })
            for _ in range(layers)
        ])
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.bins * 2)
        self.register_buffer("window", torch.hann_window(self.fft), persistent=False)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # features: [B, T, 83]
        samples = features.shape[1] * self.hop
        x = self.in_proj(features.transpose(1, 2))
        for blk in self.blocks:
            res = x
            y = blk["dw"](x).transpose(1, 2)
            y = blk["pw2"](F.gelu(blk["pw1"](blk["norm"](y)))).transpose(1, 2)
            x = res + y
        spec = self.head(self.final_norm(x.transpose(1, 2))).float()  # [B, T, 2*bins]
        log_mag, phase = spec.split(self.bins, dim=-1)
        mag = torch.exp(log_mag.clamp(-10.0, 5.0))
        # Pad 1 frame for center=True istft matching length=samples
        complex_spec = torch.polar(mag, phase).transpose(1, 2)  # [B, bins, T]
        complex_spec = F.pad(complex_spec, (0, 1), mode="replicate")
        wave = torch.istft(complex_spec, self.fft, self.hop, window=self.window, center=True, length=samples)
        mask = torch.arange(samples, device=features.device)[None] < (lengths * self.hop)[:, None]
        return wave * mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b0_mai_anh/oracle_features_cache.pt"))
    parser.add_argument("--eval-report", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/report.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_b0_vocos"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--gan-start", type=int, default=2000)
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

    model = OracleVocos1M(c).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"OracleVocos1M ready: {n_params:,} params")
    spectral = SpectralLoss(c.sample_rate).to(device)
    critics = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(0.8, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    t0 = time.perf_counter()
    scale_val = 1.0
    model.train()
    for step in range(1, args.steps + 1):
        feats, _, wave_gt, lengths = make_crop_batch(train_ds, args.batch_size, args.crop_frames, c.hop, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wave_pred = model(feats, lengths)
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
    torch.save({"model": model.state_dict(), "steps": args.steps}, args.out_dir / "oracle_vocos1m.pt")

    model.eval()
    recon_dir = args.out_dir / "recon_wav_24k"
    recon_dir.mkdir(exist_ok=True)
    eval_stft, eval_mel = [], []
    with torch.inference_mode():
        for item in eval_items:
            ef = eval_feats[item["id"]]
            feats = ef["feats"].unsqueeze(0).to(device)
            lengths = torch.tensor([ef["frames"]], dtype=torch.long, device=device)
            wave_gt = ef["wave"].unsqueeze(0).to(device)
            wave_pred = model(feats, lengths)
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
        rec = {"id": item["id"], "category": item["category"], "text": item["text"], "target_word": item["target_word"], "target_tone": item["target_tone"], "vocos_asr": hyp, "vocos_cer": round(cer, 4)}
        if item["target_word"] is not None:
            hw = norm_cer(hyp).split()
            lw = hw[-1] if hw else ""
            rec["vocos_target_tone"] = extract_tone(lw) if lw else None
            rec["vocos_tone_match"] = rec["vocos_target_tone"] == item["target_tone"]
        out_items.append(rec)

    gen_items = [x for x in out_items if x["category"] == "general"]
    pair_items = [x for x in out_items if x["category"] in ("tone_minimal_pair", "stop_coda_pair")]
    summary = {
        "params": n_params,
        "train_sec": round(train_sec, 1),
        "eval_stft_loss": round(float(np.mean(eval_stft)), 4),
        "eval_mel_l1": round(float(np.mean(eval_mel)), 4),
        "vocos_general_cer": round(float(np.mean([x["vocos_cer"] for x in gen_items])), 4),
        "vocos_pair_tone_acc": round(sum(bool(x["vocos_tone_match"]) for x in pair_items) / len(pair_items), 4),
    }
    (args.out_dir / "report.json").write_text(json.dumps({"summary": summary, "items": out_items}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4-way listening page
    rows = []
    for x in out_items:
        rows.append(
            f"<tr><td>{x['id']}</td><td>{x['text']}</td>"
            f"<td><audio controls preload='none' src='../spike_c_mai_anh/wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='../spike_b0/recon_wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='../spike_b0_gan/recon_wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='recon_wav_24k/{x['id']}.wav'></audio></td></tr>"
        )
    html = (
        "<!doctype html><meta charset='utf-8'><title>Spike B0: 4-Way Vocoder Comparison</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left;font-size:13px}tr:nth-child(even){background:#f9f9f9}</style>"
        "<h1>Spike B0: 4-Way Comparison (Original | 25k DSP Spectral | 25k DSP + GAN | Vocos-1M + GAN)</h1>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Text</th><th>Original</th><th>25k DSP (Spec)</th><th>25k DSP (+GAN)</th><th>Vocos-1M (+GAN)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (args.out_dir / "index.html").write_text(html, encoding="utf-8")
    print("\n=== SPIKE B0-VOCOS SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
