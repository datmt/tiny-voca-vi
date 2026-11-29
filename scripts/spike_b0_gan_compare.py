#!/usr/bin/env python3
"""Spike B0-GAN: Resume from spectral-only oracle_dsp.pt and apply tiny-voca's exact
gradient-norm-matched MPD+MRD GAN (training-only, 0 extra inference params) to eliminate
spectral-only static noise, then emit a 3-way side-by-side listening page."""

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
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_voca.losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss
from tiny_voca.train import crops
from spike_b0_oracle_dsp import OracleConfig, OracleDSPModel, extract_tone, make_crop_batch, norm_cer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-ckpt", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_b0/oracle_dsp.pt"))
    parser.add_argument("--cache", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b0_mai_anh/oracle_features_cache.pt"))
    parser.add_argument("--eval-report", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/report.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_b0_gan"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gan-ratio", type=float, default=0.7)
    parser.add_argument("--gan-ramp", type=int, default=1500)
    parser.add_argument("--feature-matching", type=float, default=30.0)
    parser.add_argument("--gan-scale-max", type=float, default=2000.0)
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
    spec_report = json.loads(Path("/home/dat/data/code/viii/artifacts/spike_b0/report.json").read_text(encoding="utf-8"))
    spec_by_id = {x["id"]: x for x in spec_report["items"]}

    model = OracleDSPModel(c, layers=2).to(device)
    ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    spectral = SpectralLoss(c.sample_rate).to(device)
    # Use full 5x MPD + 1x MRD(1024) with crops=1 (~6x faster on GB10 while targeting periodicity/static directly)
    critics = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    c_sched = torch.optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=args.steps, eta_min=args.lr * 0.1)

    print(f"Resumed {args.init_ckpt}. Training {args.steps} GAN steps (gan_ratio={args.gan_ratio}, fm={args.feature_matching}, ramp={args.gan_ramp})...")
    t0 = time.perf_counter()
    model.train()
    critics.train()

    scale_val = 1.0
    for step in range(1, args.steps + 1):
        feats, f0, wave_gt, lengths = make_crop_batch(train_ds, args.batch_size, args.crop_frames, c.hop, device)
        phase = 2 * math.pi * torch.rand(args.batch_size, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wave_pred = model(feats, f0, lengths, phase=phase)
        stft_loss, mel_loss = spectral(wave_pred, wave_gt, lengths * c.hop)
        recon = 2.0 * stft_loss + 10.0 * mel_loss

        fake, real, index = crops(wave_pred, wave_gt, lengths * c.hop, 8192, 1)

        # Critic step in bf16
        critic_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        d_loss.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10.0)
        critic_opt.step()

        # Generator step with tiny-voca gradient-norm matching (recomputed every 20 steps)
        critics.requires_grad_(False)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    real_features = critics(real)
                adv, fm = generator_gan_loss(real_features, critics(fake))
                gan = adv + args.feature_matching * fm
            if step == 1 or step % 20 == 0:
                recon_grad = torch.autograd.grad(recon, wave_pred, retain_graph=True)[0].gather(1, index)
                gan_grad = torch.autograd.grad(gan, wave_pred, retain_graph=True)[0].gather(1, index)
                ramp = min(1.0, step / max(args.gan_ramp, 1))
                scale_val = float((args.gan_ratio * ramp * recon_grad.norm() / gan_grad.norm().clamp_min(1e-12)).clamp(max=args.gan_scale_max).item())
            loss = recon + scale_val * gan
            loss.backward()
        finally:
            critics.requires_grad_(True)

        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        c_sched.step()

        if step % 250 == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step:5d}/{args.steps} | stft={stft_loss.item():.4f} mel={mel_loss.item():.4f} "
                f"d={d_loss.item():.3f} adv={adv.item():.3f} fm={fm.item():.4f} scale={scale_val:.1f} "
                f"| {step/max(elapsed,1e-6):.1f} it/s ({elapsed:.1f}s)",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    print(f"GAN training finished in {train_sec:.1f}s")
    torch.save({"model": model.state_dict(), "config": c.__dict__, "steps": args.steps}, args.out_dir / "oracle_dsp_gan.pt")

    # Reconstruct held-out 68 clips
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
            stft_l, mel_l = spectral(wave_pred, wave_gt, lengths * c.hop)
            eval_stft.append(float(stft_l.item()))
            eval_mel.append(float(mel_l.item()))
            w = wave_pred[0].cpu().numpy()
            peak = float(np.max(np.abs(w)))
            if peak > 0.99:
                w = w * (0.99 / peak)
            sf.write(recon_dir / f"{item['id']}.wav", w, c.sample_rate)

    print(f"Held-out 68 clips: STFT={np.mean(eval_stft):.4f}, log-mel L1={np.mean(eval_mel):.4f}")

    # PhoWhisper scoring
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
        rec = {
            "id": item["id"],
            "category": item["category"],
            "text": item["text"],
            "target_word": item["target_word"],
            "target_tone": item["target_tone"],
            "orig_cer": item["cer"],
            "orig_tone_match": item.get("tone_match"),
            "spec_cer": spec_by_id[item["id"]]["recon_cer"],
            "spec_tone_match": spec_by_id[item["id"]].get("recon_tone_match"),
            "gan_asr": hyp,
            "gan_cer": round(cer, 4),
        }
        if item["target_word"] is not None:
            hw = norm_cer(hyp).split()
            lw = hw[-1] if hw else ""
            rec["gan_target_tone"] = extract_tone(lw) if lw else None
            rec["gan_tone_match"] = rec["gan_target_tone"] == item["target_tone"]
        out_items.append(rec)

    gen_items = [x for x in out_items if x["category"] == "general"]
    pair_items = [x for x in out_items if x["category"] in ("tone_minimal_pair", "stop_coda_pair")]
    summary = {
        "steps": args.steps,
        "train_sec": round(train_sec, 1),
        "dsp_head_params": sum(p.numel() for p in model.vocoder.parameters()),
        "eval_stft_loss": round(float(np.mean(eval_stft)), 4),
        "eval_mel_l1": round(float(np.mean(eval_mel)), 4),
        "orig_general_cer": round(float(np.mean([x["orig_cer"] for x in gen_items])), 4),
        "spec_general_cer": round(float(np.mean([x["spec_cer"] for x in gen_items])), 4),
        "gan_general_cer": round(float(np.mean([x["gan_cer"] for x in gen_items])), 4),
        "orig_pair_tone_acc": round(sum(bool(x["orig_tone_match"]) for x in pair_items) / len(pair_items), 4),
        "spec_pair_tone_acc": round(sum(bool(x["spec_tone_match"]) for x in pair_items) / len(pair_items), 4),
        "gan_pair_tone_acc": round(sum(bool(x["gan_tone_match"]) for x in pair_items) / len(pair_items), 4),
    }

    (args.out_dir / "report.json").write_text(json.dumps({"summary": summary, "items": out_items}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3-way listening page: Original vs Spectral-Only 25k DSP vs GAN 25k DSP
    rows = []
    for x in out_items:
        tone_cell = ""
        if x["target_word"]:
            tone_cell = f"orig:{'OK' if x['orig_tone_match'] else 'ERR'} / spec:{'OK' if x['spec_tone_match'] else 'ERR'} / gan:{'OK' if x['gan_tone_match'] else 'ERR'}"
        rows.append(
            f"<tr><td>{x['id']}</td><td>{x['text']}</td><td>{tone_cell}</td>"
            f"<td><audio controls preload='none' src='../spike_c_mai_anh/wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='../spike_b0/recon_wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='recon_wav_24k/{x['id']}.wav'></audio></td></tr>"
        )
    html = (
        "<!doctype html><meta charset='utf-8'><title>Spike B0-GAN: 3-Way Comparison</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left;font-size:13px}tr:nth-child(even){background:#f9f9f9}</style>"
        "<h1>Spike B0-GAN: Original vs. 25k DSP (Spectral-Only) vs. 25k DSP (+ MPD/MRD GAN)</h1>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Text</th><th>Tone</th><th>Original Mai Anh</th><th>25k DSP (Spectral-Only)</th><th>25k DSP (+ GAN)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (args.out_dir / "index.html").write_text(html, encoding="utf-8")
    print("\n=== SPIKE B0-GAN SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
