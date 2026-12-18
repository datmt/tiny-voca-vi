#!/usr/bin/env python3
"""v0.2.4 candidate: fine-tune the v0.2.3 two-voice checkpoint on extra VoxCPM2 clips chosen for coverage
(word pairs missing from the original text, plus 'su tu'). The original data stays in the mix."""
import argparse, json, math, sys, time
from pathlib import Path
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "refs/tiny-voca/src"):
    sys.path.insert(0, str(ROOT / p))
from tiny_voca.losses import Discriminators, discriminator_loss, generator_gan_loss
from tiny_voca.train import crops
from tiny_voca_vi.model import ViModelConfig
from voxcpm_train_2voice import VOICE_SPECS, MultiVoiceBucketBatcher, TrainingWrapper, collate_batch, evaluate_all_voices
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--lr", type=float, default=1.2e-4)
ap.add_argument("--gan-start", type=int, default=400); ap.add_argument("--sutu-repeat", type=int, default=2)
ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/voxcpm_2voice_v024")
a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(24)
ck = torch.load(ROOT / "artifacts/voxcpm_2voice/ckpt_026000.pt", weights_only=False)
cfg = ViModelConfig.from_dict(ck["config"]); sysm = TrainingWrapper(cfg).cuda(); sysm.model.load_state_dict(ck["model"])
specs = list(VOICE_SPECS)
for vid, tag in ((0, "male1"), (1, "female2")):
    specs += [(vid, f"cov {tag}", str(ROOT / f"data/voxcpm_cov_{tag}/train_aligned.pt"))]
    specs += [(vid, f"sutu {tag}", str(ROOT / f"data/voxcpm_sutu_{tag}/train_aligned.pt"))] * a.sutu_repeat
items = []
for vid, n, p in specs:
    ds = torch.load(p, weights_only=False)
    for x in ds: x["voice_id"] = vid
    items += ds; print(n, len(ds), f"{sum(x['duration_sec'] for x in ds)/3600:.2f}h", flush=True)
cr = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).cuda()
opt = torch.optim.AdamW(sysm.parameters(), lr=a.lr, betas=(.8, .99), weight_decay=.01)
co = torch.optim.AdamW(cr.parameters(), lr=2e-4, betas=(.8, .99))
bt = MultiVoiceBucketBatcher(items, max_frames=4800, max_batch=16, seed=24); t0, scale = time.time(), 1.0
sysm.train()
for step in range(1, a.steps + 1):
    lr = a.lr * min(1, step / 500) * (.05 + .95 * .5 * (1 + math.cos(math.pi * step / a.steps)))
    for g in opt.param_groups: g["lr"] = lr
    b = collate_batch(bt.next_batch(), cfg.hop, "cuda"); opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16): loss, recon, w, m = sysm.objective(b, 0.0)
    d = 0.
    if step >= a.gan_start:
        fk, rl, ix = crops(w, b["wave"], b["frame_lengths"] * cfg.hop, 8192, 1); co.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16): dl = discriminator_loss(cr(rl), cr(fk.detach()))
        dl.backward(); nn.utils.clip_grad_norm_(cr.parameters(), 10.); co.step(); d = float(dl); cr.requires_grad_(False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad(): rf = cr(rl)
            adv, fm = generator_gan_loss(rf, cr(fk)); gan = adv + 30 * fm
        gs = step - a.gan_start + 1
        if gs == 1 or gs % 20 == 0:
            rg = torch.autograd.grad(recon, w, retain_graph=True)[0].gather(1, ix); gg = torch.autograd.grad(gan, w, retain_graph=True)[0].gather(1, ix)
            scale = float((.7 * min(1, gs / 2000) * rg.norm() / gg.norm().clamp_min(1e-12)).clamp(max=2000.))
        (loss + scale * gan).backward(); cr.requires_grad_(True)
    else: loss.backward()
    nn.utils.clip_grad_norm_(sysm.parameters(), 10.); opt.step()
    if not math.isfinite(float(loss.detach())): raise SystemExit(f"non-finite {step}")
    if step % 500 == 0 or step == 1: print(f"step {step}/{a.steps} mel={m['mel']:.3f} stft={m['stft']:.3f} dur={m['dur']:.3f} d={d:.3f} {step/(time.time()-t0):.1f} it/s", flush=True)
torch.save({"config": cfg.to_dict(), "model": sysm.model.state_dict(), "step": a.steps}, a.out_dir / "ckpt_final.pt")
print("TRAIN DONE", flush=True)
print(json.dumps(evaluate_all_voices(sysm.model, ROOT / "artifacts/spike_c_mai_anh/report.json", a.out_dir, "cuda"), ensure_ascii=False, indent=1))
