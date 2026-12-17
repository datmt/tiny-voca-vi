#!/usr/bin/env python3
"""Two-voice copy (VoxCPM2 data) of the vocoder oracle: HN-Vocos alone on REAL mel+prosody. If the +2 dB spectral-flatness (noise) gap vs the
recording persists, the vocoder/loss is the limit; if it vanishes, the features feeding it are."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "refs/tiny-voca/src"):
    sys.path.insert(0, str(ROOT / p))
from tiny_voca.losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss
from tiny_voca.train import crops
from tiny_voca_vi.model import HNVocosHead, ViModelConfig
from v02_train import lr_schedule

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=14000)
ap.add_argument("--gan-start", type=int, default=4000)
ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/voxcpm_2voice_oracle")
a = ap.parse_args()
a.out_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(1)
rng = np.random.default_rng(1)
dev, N = "cuda", 160
train = [x for v in ("male1", "female2") for x in torch.load(ROOT / f"data/voxcpm_{v}/train_aligned.pt", weights_only=False)]
val = [x for v in ("male1", "female2") for x in torch.load(ROOT / f"data/voxcpm_{v}/val_aligned.pt", weights_only=False)]
c = ViModelConfig(n_voices=1, voices=("x",), vocoder_type="hn_vocos", vocos_dim=192, vocos_hidden=384, vocos_layers=4)


class Oracle(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(83, c.channels)
        self.voc = HNVocosHead(c)

    def forward(self, mel, pros, lens, phase=None):
        h = self.proj(torch.cat(((mel - c.mel_mean) / c.mel_scale, pros), -1))
        f0 = (200.0 * torch.exp(pros[..., 0])).clamp(c.f0_min, c.f0_max)
        mask = torch.arange(mel.shape[1], device=mel.device)[None] < lens[:, None]
        return self.voc(h, lens, mask, f0=f0, voicing_prob=pros[..., 1], phase=phase)


def batch(B=16):
    M, P, W = [], [], []
    while len(M) < B:
        x = train[rng.integers(len(train))]
        if x["frames"] <= N:
            continue
        s = int(rng.integers(x["frames"] - N))
        M.append(x["mel_fp16"][s:s + N].float()); P.append(x["prosody"][s:s + N].float())
        W.append(torch.from_numpy(x["wave_int16"][s * 256:(s + N) * 256].astype(np.float32) / 32767))
    return torch.stack(M).to(dev), torch.stack(P).to(dev), torch.stack(W).to(dev)


win = torch.hann_window(1024).to(dev)
f = np.fft.rfftfreq(1024, 1 / 24000)
BANDS = [(300, 1000), (1000, 3000), (3000, 6000), (6000, 9000), (9000, 11900)]
spec = lambda w: torch.stft(w, 1024, 256, window=win, return_complex=True).abs().square().cpu().numpy()


def flat(S, lo, hi):
    s = S[(f >= lo) & (f < hi)] + 1e-12
    return 10 * np.log10(np.exp(np.log(s).mean(0)) / s.mean(0))


@torch.no_grad()
def measure(m, tag):
    m.eval(); acc = {}
    for j, x in enumerate(val):
        n = x["frames"]; pros = x["prosody"].float()[None].to(dev)
        w = m(x["mel_fp16"].float()[None].to(dev), pros, torch.tensor([n], device=dev))[0]
        r = torch.from_numpy(x["wave_int16"].astype(np.float32) / 32767).to(dev)
        if j % 30 == 0:
            sf.write(a.out_dir / f"{x['id']}_{tag}.wav", w.cpu().numpy(), 24000)
            sf.write(a.out_dir / f"{x['id']}_real.wav", r.cpu().numpy(), 24000)
        S, S0 = spec(w)[:, :n], spec(r)[:, :n]
        p = x["prosody"].numpy(); v = p[:, 1] > .5; q = p[:, 2] < np.percentile(p[:, 2], 10)
        for k, mk in (("voiced", v & ~q), ("unvoiced", ~v & ~q), ("pause", q)):
            if mk.sum() < 4: continue
            for lo, hi in BANDS:
                i = (f >= lo) & (f < hi)
                lv = np.median(10 * np.log10(S[i][:, mk].mean(0) + 1e-10) - 10 * np.log10(S0[i][:, mk].mean(0) + 1e-10))
                acc.setdefault(k, {}).setdefault(lo, []).append((lv, np.median(flat(S[:, mk], lo, hi) - flat(S0[:, mk], lo, hi))))
    m.train(); out = {}
    for k, d in acc.items():
        out[k] = {lo: [round(float(np.median([y[0] for y in z])), 1), round(float(np.median([y[1] for y in z])), 1)] for lo, z in d.items()}
        print(f"  [{tag}] {k:9s} " + " ".join(f"{lo}: {o[0]:+.1f}/{o[1]:+.1f}" for lo, o in out[k].items()), flush=True)
    return out


m = Oracle().to(dev); sl = SpectralLoss(24000).to(dev)
cr = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(.8, .99), weight_decay=.01)
co = torch.optim.AdamW(cr.parameters(), lr=3e-4, betas=(.8, .99))
t0, scale, res = time.perf_counter(), 1.0, {}
for step in range(1, a.steps + 1):
    for g in opt.param_groups: g["lr"] = lr_schedule(step, 4e-4, min(1000, a.steps // 10), a.steps)
    M, P, W = batch(); L = torch.full((len(M),), N, device=dev)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        w = m(M, P, L, 2 * math.pi * torch.rand(len(M), device=dev))
        st, ml = sl(w, W, L * 256); recon = 2 * st + 10 * ml
    if step >= a.gan_start:
        fk, rl, idx = crops(w, W, L * 256, 8192, 1)
        co.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16): dl = discriminator_loss(cr(rl), cr(fk.detach()))
        dl.backward(); nn.utils.clip_grad_norm_(cr.parameters(), 10.); co.step()
        cr.requires_grad_(False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad(): rf = cr(rl)
            adv, fm = generator_gan_loss(rf, cr(fk)); gan = adv + 30 * fm
        gs = step - a.gan_start + 1
        if gs == 1 or gs % 20 == 0:
            rg = torch.autograd.grad(recon, w, retain_graph=True)[0].gather(1, idx)
            gg = torch.autograd.grad(gan, w, retain_graph=True)[0].gather(1, idx)
            scale = float((.7 * min(1., gs / 2000) * rg.norm() / gg.norm().clamp_min(1e-12)).clamp(max=2000.))
        (recon + scale * gan).backward(); cr.requires_grad_(True)
    else:
        recon.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 10.); opt.step()
    if not math.isfinite(float(recon.detach())): raise SystemExit(f"non-finite loss at {step}")
    if step % 1000 == 0 or step == 1: print(f"step {step}/{a.steps} mel={float(ml.detach()):.3f} stft={float(st.detach()):.3f} {step/(time.perf_counter()-t0):.1f} it/s", flush=True)
    if step in (a.gan_start - 1, a.gan_start + (a.steps - a.gan_start) // 2, a.steps):
        res[step] = measure(m, f"s{step}")
torch.save(m.state_dict(), a.out_dir / "oracle.pt")
(a.out_dir / "report.json").write_text(json.dumps(res, indent=1))
print("ORACLE DONE")
