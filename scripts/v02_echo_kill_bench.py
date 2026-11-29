#!/usr/bin/env python3
"""Phase A (Steps A.1 + A.2 + A.3):
1. Define HN-Vocos (Harmonic-Conditioned Vocos) & iSTFTNet-mini (8x->4x + 32-pt 1.33ms iSTFT),
   both 100% ONNX opset-17 exportable with ZERO DFT ops.
2. Benchmark full-TTS ONNX FP16 Brotli size, parity, and 1-thread native CPU RTF first!
3. Train both oracle heads on our cached 45m Mai Anh features (~5 min each on GB10),
   score with PhoWhisper-medium, and emit a 4-way echo-kill listening page:
   Original Mai Anh | v0.1 Vocos-1M | HN-Vocos | iSTFTNet-mini."""

import argparse
import gzip
import json
import math
import sys
import time
from pathlib import Path

import brotli
import jiwer
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tiny_voca.export import _analysis_kernels, _envelope_rows, _synthesis_kernel
from tiny_voca.losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss
from tiny_voca.model import pulse_train
from tiny_voca.train import crops
from tiny_voca_vi.blocks import _FrameOwners
from tiny_voca_vi.g2p import phonemize
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig
from spike_a_export_bench import convert_weights_to_fp16_storage, measure_sizes
from spike_b0_oracle_dsp import OracleConfig, extract_tone, make_crop_batch, norm_cer


# ---------------------------------------------------------------------------
# Candidate A1: HN-Vocos (Harmonic-Conditioned Vocos, 1024-pt STFT, pitch-locked)
# ---------------------------------------------------------------------------
class HNVocosHead(nn.Module):
    """Pitch-locked Harmonic-Conditioned Vocos:
    - Generates pulse_train(f0) -> 1024-pt STFT (H_re, H_im)
    - Conditions ConvNeXt on [hidden, proj(H_re, H_im)]
    - Predicts complex harmonic filter (M_mag, M_phase) multiplying (H_re, H_im)
      PLUS additive unvoiced residual (R_mag, R_phase) for crisp r/s/x fricatives."""

    def __init__(self, in_channels: int, dim: int = 224, hidden: int = 448, layers: int = 4, fft: int = 1024, hop: int = 256):
        super().__init__()
        self.fft = fft
        self.hop = hop
        self.bins = fft // 2 + 1
        self.sample_rate = 24000
        self.harmonic_limit = 0.47

        self.in_proj = nn.Conv1d(in_channels, dim, 7, padding=3)
        self.harm_proj = nn.Conv1d(self.bins * 2, dim, 1)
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
        # Predict [M_logmag(513), M_phase(513), R_logmag(513), R_phase(513)]
        self.head = nn.Linear(dim, self.bins * 4)
        # Initialize harmonic filter near quiet flat, residual very quiet
        nn.init.zeros_(self.head.bias)
        self.head.bias.data[: self.bins] = -1.5
        self.head.bias.data[2 * self.bins : 3 * self.bins] = -4.0

        window = torch.hann_window(fft)
        self.register_buffer("window", window, persistent=False)
        re_k, im_k = _analysis_kernels(window)
        self.register_buffer("analysis_kernel", torch.cat((re_k, im_k)), persistent=False)
        self.register_buffer("synth_kernel", _synthesis_kernel(window), persistent=False)
        prefix, steady = _envelope_rows(window)
        self.register_buffer("env_prefix", prefix[None], persistent=False)
        self.register_buffer("env_steady", steady[None], persistent=False)
        self.register_buffer("ramp", torch.arange(hop, dtype=torch.float32) / hop, persistent=False)
        self.phase_steps = 1 << 24

    def _pulses_onnx(self, f0: torch.Tensor) -> torch.Tensor:
        knots = torch.log(f0.clamp_min(1.0))
        knots = torch.cat((knots, knots[:, -1:]), dim=1)
        low, high = knots[:, :-1, None], knots[:, 1:, None]
        freq = torch.exp(low * (1.0 - self.ramp) + high * self.ramp)
        within = torch.cumsum(freq / self.sample_rate, dim=2)
        whole_frame = within[:, :, -1]
        steps = torch.round((whole_frame - torch.floor(whole_frame)) * self.phase_steps).long()
        start = torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps
        cycles = within + start[:, :, None]
        theta = (2 * math.pi * (cycles - torch.floor(cycles))).reshape(f0.shape[0], -1)
        freq = freq.reshape(f0.shape[0], -1)
        harmonics = (self.harmonic_limit * self.sample_rate / freq).clamp_min(1.0)
        whole = torch.floor(harmonics)
        denom = 2.0 * torch.sin(theta / 2.0)
        tiny = denom.abs() < 1e-6
        core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denom), denom) - 0.5)
        wave = core + (harmonics - whole) * torch.cos((whole + 1.0) * theta)
        return wave * torch.sqrt(2.0 / harmonics)

    def forward_train(self, features: torch.Tensor, f0: torch.Tensor, lengths: torch.Tensor, phase=None) -> torch.Tensor:
        # features: [B, T, C_in], f0: [B, T]
        T = features.shape[1]
        samples = T * self.hop
        pulses = pulse_train(f0, self.sample_rate, self.hop, self.harmonic_limit, phase)
        # STFT of pulse train (drop trailing frame so shape is [B, bins, T])
        h_spec = torch.stft(pulses.float(), self.fft, self.hop, window=self.window, center=True, pad_mode="constant", return_complex=True)[..., :T]
        h_re, h_im = h_spec.real, h_spec.imag  # [B, bins, T]
        # Scale harmonic STFT to ~O(1) for stable neural conditioning
        h_feat = torch.cat((h_re, h_im), dim=1) * 0.05  # [B, 2*bins, T]

        x = self.in_proj(features.transpose(1, 2)) + self.harm_proj(h_feat.to(features.dtype))
        for blk in self.blocks:
            res = x
            y = blk["dw"](x).transpose(1, 2)
            y = blk["pw2"](F.gelu(blk["pw1"](blk["norm"](y)))).transpose(1, 2)
            x = res + y
        out = self.head(self.final_norm(x.transpose(1, 2))).float()  # [B, T, 4*bins]
        m_lm, m_ph, r_lm, r_ph = out.split(self.bins, dim=-1)
        m_mag = torch.exp(m_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        m_ph = m_ph.transpose(1, 2)
        f_re, f_im = m_mag * torch.cos(m_ph), m_mag * torch.sin(m_ph)
        # Complex multiply harmonic excitation by predicted filter
        v_re = h_re * f_re - h_im * f_im
        v_im = h_re * f_im + h_im * f_re
        # Additive unvoiced residual
        r_mag = torch.exp(r_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        r_ph = r_ph.transpose(1, 2)
        tot_re = v_re + r_mag * torch.cos(r_ph)
        tot_im = v_im + r_mag * torch.sin(r_ph)

        c_spec = F.pad(torch.complex(tot_re, tot_im), (0, 1), mode="replicate")
        wave = torch.istft(c_spec, self.fft, self.hop, window=self.window, center=True, length=samples)
        mask = torch.arange(samples, device=features.device)[None] < (lengths * self.hop)[:, None]
        return wave * mask

    def forward_onnx(self, features: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        T = features.shape[1]
        samples = T * self.hop
        pulses = self._pulses_onnx(f0)
        padded = F.pad(pulses[:, None], (self.fft // 2, self.fft // 2))
        analysis = F.conv1d(padded, self.analysis_kernel, stride=self.hop)[:, :, :T]  # [1, 2*bins, T]
        h_re, h_im = analysis.split(self.bins, dim=1)
        x = self.in_proj(features.transpose(1, 2)) + self.harm_proj(analysis * 0.05)
        for blk in self.blocks:
            res = x
            y = blk["dw"](x).transpose(1, 2)
            y = blk["pw2"](F.gelu(blk["pw1"](blk["norm"](y)))).transpose(1, 2)
            x = res + y
        out = self.head(self.final_norm(x.transpose(1, 2)))
        m_lm, m_ph, r_lm, r_ph = out.split(self.bins, dim=-1)
        m_mag = torch.exp(m_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        m_ph = m_ph.transpose(1, 2)
        f_re, f_im = m_mag * torch.cos(m_ph), m_mag * torch.sin(m_ph)
        v_re = h_re * f_re - h_im * f_im
        v_im = h_re * f_im + h_im * f_re
        r_mag = torch.exp(r_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        r_ph = r_ph.transpose(1, 2)
        tot_re = v_re + r_mag * torch.cos(r_ph)
        tot_im = v_im + r_mag * torch.sin(r_ph)
        stacked = F.pad(torch.cat((tot_re, tot_im), dim=1), (0, 1), mode="replicate")
        wave = F.conv_transpose1d(stacked, self.synth_kernel, stride=self.hop, padding=self.fft // 2)[:, 0, :samples]
        steady = self.env_steady.expand(T - 1, -1)
        env = torch.cat((self.env_prefix, steady)).reshape(1, -1)
        return wave / env


# ---------------------------------------------------------------------------
# Candidate A2: iSTFTNet-mini (8x -> 4x depthwise-separable MRF + 32-pt 1.33ms iSTFT)
# ---------------------------------------------------------------------------
class DWSepResBlock(nn.Module):
    """Fast non-dilated depthwise-separable residual block (WASM SIMD + ARM64 ORT safe)."""

    def __init__(self, channels: int, kernels=(3, 7)):
        super().__init__()
        self.convs = nn.ModuleList()
        for k in kernels:
            self.convs.append(nn.Sequential(
                nn.LeakyReLU(0.1),
                nn.Conv1d(channels, channels, k, padding=k // 2, groups=channels),
                nn.Conv1d(channels, channels, 1),
                nn.LeakyReLU(0.1),
                nn.Conv1d(channels, channels, k, padding=k // 2, groups=channels),
                nn.Conv1d(channels, channels, 1),
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = x + conv(x)
        return x


class ISTFTNetMiniHead(nn.Module):
    """~0.75M-param upsampling iSTFTNet: 8x -> 4x upsample (hop 256 -> 8) + 32-pt (1.33ms) iSTFT!
    Hall reverb is physically impossible with a 1.33ms window, and the fixed iSTFT kernel is only 4 KB!"""

    def __init__(self, in_channels: int, base_ch: int = 192):
        super().__init__()
        self.hop = 256
        self.istft_fft = 32
        self.istft_hop = 8
        self.bins = self.istft_fft // 2 + 1  # 17

        self.in_conv = nn.Conv1d(in_channels, base_ch, 7, padding=3)
        # Stage 1: 8x upsample (192 -> 96)
        self.up1 = nn.ConvTranspose1d(base_ch, base_ch // 2, kernel_size=16, stride=8, padding=4)
        self.res1_a = DWSepResBlock(base_ch // 2, kernels=(3, 7))
        self.res1_b = DWSepResBlock(base_ch // 2, kernels=(5, 11))
        # Stage 2: 4x upsample (96 -> 48), now frame rate = 3000 Hz (hop = 8 samples = 0.33ms)
        self.up2 = nn.ConvTranspose1d(base_ch // 2, base_ch // 4, kernel_size=8, stride=4, padding=2)
        self.res2_a = DWSepResBlock(base_ch // 4, kernels=(3, 7))
        self.res2_b = DWSepResBlock(base_ch // 4, kernels=(5, 11))

        self.out_conv = nn.Conv1d(base_ch // 4, self.bins * 2, 3, padding=1)
        window = torch.hann_window(self.istft_fft)
        self.register_buffer("window", window, persistent=False)
        self.register_buffer("synth_kernel", _synthesis_kernel(window), persistent=False)
        prefix, steady = _envelope_rows(window)
        self.register_buffer("env_prefix", prefix[None], persistent=False)
        self.register_buffer("env_steady", steady[None], persistent=False)

    def _predict_spec(self, features: torch.Tensor):
        x = self.in_conv(features.transpose(1, 2))
        x = self.up1(F.leaky_relu(x, 0.1))
        x = 0.5 * (self.res1_a(x) + self.res1_b(x))
        x = self.up2(F.leaky_relu(x, 0.1))
        x = 0.5 * (self.res2_a(x) + self.res2_b(x))
        spec = self.out_conv(F.leaky_relu(x, 0.1)).float()  # [B, 34, T*32]
        log_mag, phase = spec.split(self.bins, dim=1)
        mag = torch.exp(log_mag.clamp(-10.0, 5.0))
        return mag, phase

    def forward_train(self, features: torch.Tensor, f0: torch.Tensor, lengths: torch.Tensor, phase=None) -> torch.Tensor:
        samples = features.shape[1] * self.hop
        mag, ph = self._predict_spec(features)
        c_spec = F.pad(torch.polar(mag, ph), (0, 1), mode="replicate")
        wave = torch.istft(c_spec, self.istft_fft, self.istft_hop, window=self.window, center=True, length=samples)
        mask = torch.arange(samples, device=features.device)[None] < (lengths * self.hop)[:, None]
        return wave * mask

    def forward_onnx(self, features: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        T_sub = features.shape[1] * (self.hop // self.istft_hop)
        samples = features.shape[1] * self.hop
        mag, ph = self._predict_spec(features)
        re, im = mag * torch.cos(ph), mag * torch.sin(ph)
        stacked = F.pad(torch.cat((re, im), dim=1), (0, 1), mode="replicate")
        wave = F.conv_transpose1d(stacked, self.synth_kernel, stride=self.istft_hop, padding=0)[:, 0, self.istft_fft // 2 : self.istft_fft // 2 + samples]
        steady = self.env_steady.expand(T_sub - 1, -1)
        env = torch.cat((self.env_prefix, steady)).reshape(1, -1)
        return wave / env


# ---------------------------------------------------------------------------
# Dummy Full-TTS ONNX wrapper to benchmark real end-to-end size & 1-thread RTF
# ---------------------------------------------------------------------------
class DummyFullTTSExport(nn.Module):
    def __init__(self, head_type: str):
        super().__init__()
        self.cfg = ViModelConfig(vocos_fft=1024)
        self.base = TinyVocaVi(self.cfg)
        self.head_type = head_type
        if head_type == "hn_vocos":
            self.new_head = HNVocosHead(self.cfg.channels)
        elif head_type == "istftnet_mini":
            self.new_head = ISTFTNetMiniHead(self.cfg.channels)
        else:
            raise ValueError(head_type)
        # Drop old vocoder so param count & ONNX size are exact
        self.base.vocoder = nn.Identity()

    def forward(self, phoneme_ids, tone_ids, syl_pos, speed, pitch_shift, pause):
        m, c = self.base, self.cfg
        x = m.phoneme_emb(phoneme_ids) + m.tone_emb(tone_ids) + m.syl_pos_emb(syl_pos)
        hidden = m.encoder(x, None)
        dur_out = m.duration(hidden, None)
        is_sil = tone_ids == 0
        raw = (torch.exp(dur_out[..., 0].clamp(0.0, math.log1p(250.0))) - 1.0).clamp(2.0, 20.0)
        scaled = torch.where(is_sil, raw * pause, raw) / speed
        present = (~is_sil) | (dur_out[..., 1] > 0.0)
        eff = torch.where(present, scaled, torch.zeros_like(scaled))
        cum = torch.round(eff.cumsum(1)).long()
        prev = F.pad(cum[:, :-1], (1, 0), value=0)
        durations = torch.where(~is_sil, (cum - prev).clamp_min(1), (cum - prev).clamp_min(0))
        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total, device=phoneme_ids.device)[None]
        index = _FrameOwners.apply(ends, frame)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        rel = (offset.to(hidden.dtype) + 0.5) / owned
        feat = torch.stack((rel, 1.0 - rel, torch.log1p(owned.to(hidden.dtype)) / 4.0), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])) + m.frame_position(feat)
        pros_h = m.prosody_stack(expanded, None)
        pros = m.prosody_head(pros_h)
        pitch = pros[..., 0] + pitch_shift * (math.log(2.0) / 12.0)
        voiced = (pros[..., 1] > 0.0).to(pros.dtype)
        cond = torch.stack((pitch.clamp(-2.0, 1.5), voiced, pros[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(pros_h + m.prosody_projection(cond), None)
        f0 = (c.pitch_reference_hz * torch.exp(pitch)).clamp(c.f0_min, c.f0_max)
        return self.new_head.forward_onnx(acoustic, f0), durations


def bench_onnx_candidates(out_dir: Path):
    print("=== STEP A.1: Full-TTS ONNX Speed & Size Pre-Benchmark ===")
    utt = phonemize("Tổng Bí thư, Chủ tịch nước Tô Lâm khẳng định Việt Nam ủng hộ và tin tưởng Campuchia sẽ tổ chức thành công Hội nghị cấp cao Pháp ngữ lần thứ hai mươi.")
    inp = (
        torch.tensor([utt.phoneme_ids], dtype=torch.long),
        torch.tensor([utt.tone_ids], dtype=torch.long),
        torch.tensor([utt.syl_pos], dtype=torch.long),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float32),
    )
    in_names = ["phoneme_ids", "tone_ids", "syl_pos", "speed", "pitch_shift", "pause"]
    out_names = ["audio", "durations"]
    dyn = {"phoneme_ids": {1: "tokens"}, "tone_ids": {1: "tokens"}, "syl_pos": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}

    bench_summary = {}
    for name in ("hn_vocos", "istftnet_mini"):
        torch.manual_seed(42)
        m = DummyFullTTSExport(name).eval()
        with torch.no_grad():
            m.base.duration.out.bias[0] = 1.9
            m.base.duration.out.bias[1] = 0.5
        n_total = sum(p.numel() for p in m.parameters())
        n_head = sum(p.numel() for p in m.new_head.parameters())
        fp32_p = out_dir / f"bench_{name}_fp32.onnx"
        fp16_p = out_dir / f"bench_{name}_fp16.onnx"
        with torch.no_grad():
            torch.onnx.export(m, inp, str(fp32_p), input_names=in_names, output_names=out_names, dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
        convert_weights_to_fp16_storage(fp32_p, fp16_p)
        sizes = measure_sizes(fp16_p)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])
        feed = {k: v.numpy() for k, v in zip(in_names, inp)}
        for _ in range(3):
            sess.run(None, feed)
        ts = []
        for _ in range(10):
            t = time.perf_counter()
            oa, _ = sess.run(None, feed)
            ts.append(time.perf_counter() - t)
        audio_sec = oa.shape[1] / 24000.0
        med_ms = float(np.median(ts) * 1000.0)
        rtf = (med_ms / 1000.0) / audio_sec

        # Verify train-vs-onnx head parity on same acoustic features
        with torch.no_grad():
            dummy_feat = torch.randn(1, 64, 192)
            dummy_f0 = torch.full((1, 64), 210.0)
            w_tr = m.new_head.forward_train(dummy_feat, dummy_f0, torch.tensor([64]))
            w_ox = m.new_head.forward_onnx(dummy_feat, dummy_f0)
            head_diff = float((w_tr - w_ox).abs().max().item())

        row = {
            "total_params_m": round(n_total / 1e6, 2),
            "head_params_m": round(n_head / 1e6, 2),
            **sizes,
            "audio_sec": round(audio_sec, 2),
            "median_ms_1t": round(med_ms, 1),
            "rtf_1t": round(rtf, 4),
            "head_train_vs_onnx_diff": round(head_diff, 6),
        }
        bench_summary[name] = row
        print(
            f"  {name:15s} | total={row['total_params_m']:.2f}M (head={row['head_params_m']:.2f}M) "
            f"| raw={row['raw_mb']:5.2f}MB br={row['brotli_mb']:5.2f}MB "
            f"| 1T={row['median_ms_1t']:5.1f}ms / {row['audio_sec']:.2f}s (RTF={row['rtf_1t']:.4f}, {1/row['rtf_1t']:.0f}x RT) "
            f"| head_diff={row['head_train_vs_onnx_diff']:.6f}"
        )
    return bench_summary


def train_oracle_candidate(name: str, head: nn.Module, train_ds, eval_feats, eval_items, out_dir: Path, device: str, steps: int = 4500, gan_start: int = 2000):
    print(f"\n=== STEP A.2: Training Oracle {name} ({sum(p.numel() for p in head.parameters()):,} params, {steps} steps) ===")
    head = head.to(device)
    spectral = SpectralLoss(24000).to(device)
    critics = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(0.8, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-5)

    t0 = time.perf_counter()
    scale_val = 1.0
    head.train()
    for step in range(1, steps + 1):
        feats, f0, wave_gt, lengths = make_crop_batch(train_ds, 16, 256, 256, device)
        phase = 2 * math.pi * torch.rand(16, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wave_pred = head.forward_train(feats, f0, lengths, phase=phase)
        stft_l, mel_l = spectral(wave_pred, wave_gt, lengths * 256)
        recon = 2.0 * stft_l + 10.0 * mel_l

        d_val = 0.0
        if step >= gan_start:
            fake, real, index = crops(wave_pred, wave_gt, lengths * 256, 8192, 1)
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
                gstep = step - gan_start + 1
                if gstep == 1 or gstep % 20 == 0:
                    rg = torch.autograd.grad(recon, wave_pred, retain_graph=True)[0].gather(1, index)
                    gg = torch.autograd.grad(gan, wave_pred, retain_graph=True)[0].gather(1, index)
                    ramp = min(1.0, gstep / 600.0)
                    scale_val = float((0.7 * ramp * rg.norm() / gg.norm().clamp_min(1e-12)).clamp(max=2000.0).item())
                (recon + scale_val * gan).backward()
            finally:
                critics.requires_grad_(True)
        else:
            recon.backward()

        nn.utils.clip_grad_norm_(head.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            el = time.perf_counter() - t0
            print(f"  [{name}] step {step:4d}/{steps} | stft={stft_l.item():.4f} mel={mel_l.item():.4f} d={d_val:.3f} | {step/max(el,1e-6):.1f} it/s ({el:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t0
    torch.save({"model": head.state_dict(), "steps": steps}, out_dir / f"oracle_{name}.pt")

    recon_dir = out_dir / f"wav_{name}"
    recon_dir.mkdir(exist_ok=True)
    head.eval()
    eval_stft, eval_mel = [], []
    with torch.inference_mode():
        for item in eval_items:
            ef = eval_feats[item["id"]]
            feats = ef["feats"].unsqueeze(0).to(device)
            f0 = ef["f0"].unsqueeze(0).to(device)
            lengths = torch.tensor([ef["frames"]], dtype=torch.long, device=device)
            wave_gt = ef["wave"].unsqueeze(0).to(device)
            wave_pred = head.forward_train(feats, f0, lengths)
            sl, ml = spectral(wave_pred, wave_gt, lengths * 256)
            eval_stft.append(float(sl.item()))
            eval_mel.append(float(ml.item()))
            w = wave_pred[0].cpu().numpy()
            peak = float(np.max(np.abs(w))) if w.size else 0.0
            if peak > 0.98:
                w = w * (0.98 / peak)
            sf.write(recon_dir / f"{item['id']}.wav", w, 24000)

    del critics
    torch.cuda.empty_cache()
    return {
        "train_sec": round(train_sec, 1),
        "eval_stft": round(float(np.mean(eval_stft)), 4),
        "eval_mel": round(float(np.mean(eval_mel)), 4),
        "wav_dir": recon_dir,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--gan-start", type=int, default=2000)
    args = parser.parse_args()

    out_dir = Path("/home/dat/data/code/viii/artifacts/v02_echo_kill")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bench = bench_onnx_candidates(out_dir)
    if args.bench_only:
        (out_dir / "bench.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
        return

    cached = torch.load("/home/dat/data/code/viii/data/spike_b0_mai_anh/oracle_features_cache.pt", weights_only=False)
    train_ds, eval_feats = cached["train"], cached["eval"]
    eval_items = json.loads(Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/report.json").read_text(encoding="utf-8"))["items"]

    res_hn = train_oracle_candidate("hn_vocos", HNVocosHead(83), train_ds, eval_feats, eval_items, out_dir, device, args.steps, args.gan_start)
    res_is = train_oracle_candidate("istftnet_mini", ISTFTNetMiniHead(83), train_ds, eval_feats, eval_items, out_dir, device, args.steps, args.gan_start)

    # Score both with PhoWhisper-medium
    print("\n=== STEP A.3: Scoring both echo-kill candidates with PhoWhisper-medium ===")
    proc = AutoProcessor.from_pretrained("vinai/PhoWhisper-medium")
    asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float16).to(device).eval()

    scores = {"hn_vocos": {"gen": [], "pair": []}, "istftnet_mini": {"gen": [], "pair": []}}
    for name, res in (("hn_vocos", res_hn), ("istftnet_mini", res_is)):
        for item in eval_items:
            w24, _ = sf.read(res["wav_dir"] / f"{item['id']}.wav", dtype="float32")
            w16 = resample_poly(w24, 2, 3).astype(np.float32)
            inp = proc(w16, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                ids = asr.generate(inp.input_features.to(device=device, dtype=torch.float16), language="vi", task="transcribe", max_new_tokens=128)
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            cer = float(jiwer.cer(norm_cer(item["text"]), norm_cer(hyp)))
            if item["category"] == "general":
                scores[name]["gen"].append(cer)
            else:
                hw = norm_cer(hyp).split()
                lw = hw[-1] if hw else ""
                scores[name]["pair"].append(extract_tone(lw) == item["target_tone"] if lw else False)

    summary = {
        "onnx_bench": bench,
        "hn_vocos": {
            "train_sec": res_hn["train_sec"], "eval_stft": res_hn["eval_stft"], "eval_mel": res_hn["eval_mel"],
            "general_cer": round(float(np.mean(scores["hn_vocos"]["gen"])), 4),
            "pair_tone_acc": round(float(np.mean(scores["hn_vocos"]["pair"])), 4),
        },
        "istftnet_mini": {
            "train_sec": res_is["train_sec"], "eval_stft": res_is["eval_stft"], "eval_mel": res_is["eval_mel"],
            "general_cer": round(float(np.mean(scores["istftnet_mini"]["gen"])), 4),
            "pair_tone_acc": round(float(np.mean(scores["istftnet_mini"]["pair"])), 4),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4-way listening page: Original | v0.1 Vocos-1M | HN-Vocos | iSTFTNet-mini
    rows = []
    for item in eval_items:
        cid = item["id"]
        rows.append(
            f"<tr><td>{cid}</td><td>{item['text']}</td>"
            f"<td><audio controls preload='none' src='../spike_c_mai_anh/wav_24k/{cid}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='../spike_b0_vocos/recon_wav_24k/{cid}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='wav_hn_vocos/{cid}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='wav_istftnet_mini/{cid}.wav'></audio></td></tr>"
        )
    html = (
        "<!doctype html><meta charset='utf-8'><title>Phase A: Echo-Kill Comparison</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left;font-size:13px}tr:nth-child(even){background:#f9f9f9}"
        "audio{width:190px}</style>"
        "<h1>Phase A: Echo-Kill Vocoder Comparison (Original | v0.1 Vocos-1M | HN-Vocos | iSTFTNet-mini)</h1>"
        f"<pre>{json.dumps(summary, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Text</th><th>Original Mai Anh</th><th>v0.1 Vocos-1M (echo)</th><th>HN-Vocos (pitch-locked)</th><th>iSTFTNet-mini (1.33ms iSTFT)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    print("\n=== PHASE A ECHO-KILL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
