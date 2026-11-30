#!/usr/bin/env python3
"""v0.2.1: fine-tune the v0.2 3-voice checkpoint with p-rich Quỳnh Anh data (all voices kept in the mix)."""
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
from v02_train import VOICE_SPECS, MultiVoiceBucketBatcher, TrainingWrapper, collate_batch, evaluate_all_voices
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--lr", type=float, default=1.2e-4)
ap.add_argument("--gan-start", type=int, default=400); ap.add_argument("--repeat", type=int, default=2)
ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/v021_p")
a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(21)
ck = torch.load(ROOT / "artifacts/v02_3voice_hnvocos/ckpt_026000.pt", weights_only=False)
cfg = ViModelConfig.from_dict(ck["config"]); sysm = TrainingWrapper(cfg).cuda(); sysm.model.load_state_dict(ck["model"])
items = []
for vid, n, p in VOICE_SPECS + [(1, "QA p-rich", str(ROOT / "data/v021_quynh_anh_p/train_aligned.pt"))] * a.repeat:
    ds = torch.load(p, weights_only=False)
    for x in ds: x["voice_id"] = vid
    items += ds; print(n, len(ds))
cr = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).cuda()
opt = torch.optim.AdamW(sysm.parameters(), lr=a.lr, betas=(.8, .99), weight_decay=.01)
co = torch.optim.AdamW(cr.parameters(), lr=2e-4, betas=(.8, .99))
bt = MultiVoiceBucketBatcher(items, max_frames=4800, max_batch=16, seed=21); t0, scale = time.time(), 1.0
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
