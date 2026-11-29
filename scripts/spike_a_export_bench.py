#!/usr/bin/env python3
"""Spike A: Export Vietnamese-adapted TinyVoca ONNX graphs (DSP + Vocos-1M fallback)
with random weights in FP32 and FP16-stored/FP32-compute, verify ORT 1-thread parity
& speed, measure compressed sizes, and emit a browser ORT-web WASM benchmark page."""

import gzip
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import brotli
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch.nn import functional as F

# Reuse proven building blocks from Apache-2.0 n4ze3m/tiny-voca
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
from tiny_voca.model import Predictor, SourceFilter, Stack
from tiny_voca.export import (
    _FrameOwners,
    _analysis_kernels,
    _cepstrum_matrices,
    _envelope_rows,
    _synthesis_kernel,
)


@dataclass(frozen=True)
class ViConfig:
    name: str = "tinyvoca_vi_3m"
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    vocab_size: int = 80       # Northern VI phonemes + specials
    n_tones: int = 7           # 0=none, 1..6=ngang..nặng
    n_syl_pos: int = 4         # 0=onset, 1=medial/nucleus, 2=coda, 3=non-syllabic
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 2   # 2 blocks (~3.1M) vs 5 blocks (~4.5M)
    dropout: float = 0.0
    predictor_channels: int = 128
    # Source-filter DSP head (~25.8k params)
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    max_tokens: int = 256
    max_frames: int = 1500     # 16s max per chunk
    pitch_reference_hz: float = 200.0
    vocoder_type: str = "dsp"  # "dsp" or "vocos_1m"


class Vocos1MHead(nn.Module):
    """~1M-param ConvNeXt + fixed-kernel iSTFT fallback vocoder (zero DFT ops)."""

    def __init__(self, c: ViConfig, dim: int = 256, hidden: int = 512, layers: int = 4):
        super().__init__()
        self.fft = 1024
        self.hop = c.hop
        self.bins = self.fft // 2 + 1
        self.in_proj = nn.Conv1d(c.channels, dim, 7, padding=3)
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
        self.head = nn.Linear(dim, self.bins * 2)  # log-mag + phase
        window = torch.hann_window(self.fft)
        self.register_buffer("synth_kernel", _synthesis_kernel(window), persistent=False)
        prefix, steady = _envelope_rows(window)
        self.register_buffer("env_prefix", prefix[None], persistent=False)
        self.register_buffer("env_steady", steady[None], persistent=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [1, N, C]
        samples = hidden.shape[1] * self.hop
        x = self.in_proj(hidden.transpose(1, 2))  # [1, D, N]
        for blk in self.blocks:
            res = x
            y = blk["dw"](x).transpose(1, 2)
            y = blk["pw2"](F.gelu(blk["pw1"](blk["norm"](y)))).transpose(1, 2)
            x = res + y
        spec = self.head(self.final_norm(x.transpose(1, 2)))  # [1, N, 2*bins]
        log_mag, phase = spec.split(self.bins, dim=-1)
        mag = torch.exp(log_mag.clamp(-10.0, 5.0))
        real = (mag * torch.cos(phase)).transpose(1, 2)
        imag = (mag * torch.sin(phase)).transpose(1, 2)
        # Pad 1 trailing frame so conv_transpose1d covers full samples cleanly
        stacked = torch.cat((real, imag), dim=1)  # [1, 2*bins, N]
        stacked = F.pad(stacked, (0, 1), mode="replicate")
        wave = F.conv_transpose1d(stacked, self.synth_kernel, stride=self.hop, padding=self.fft // 2)[:, 0, :samples]
        steady = self.env_steady.expand(samples // self.hop - 1, -1)
        envelope = torch.cat((self.env_prefix, steady)).reshape(1, -1)
        return wave / envelope


class TinyVocaViExport(nn.Module):
    """Single-speaker Vietnamese TinyVoca graph with exact V1 ONNX interface."""

    def __init__(self, c: ViConfig):
        super().__init__()
        self.config = c
        self.phoneme_emb = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.tone_emb = nn.Embedding(c.n_tones, c.channels)
        self.syl_pos_emb = nn.Embedding(c.n_syl_pos, c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        self.duration = Predictor(c, 2)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        self.prosody_head = nn.Linear(c.channels, 3)  # log_f0, voicing_logit, energy
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)

        if c.vocoder_type == "dsp":
            self.vocoder = SourceFilter(c)
            # Precompute ONNX-friendly conv/matmul DSP tables (zero DFT ops)
            causal = list(range(c.cep_causal))
            anti = [c.synth_fft - 1 - i for i in range(c.cep_anti)]
            for name, (re, im) in (
                ("harmonic", _cepstrum_matrices(causal + anti, c.synth_fft)),
                ("noise", _cepstrum_matrices(list(range(c.noise_cep)), c.noise_fft)),
            ):
                self.register_buffer(f"{name}_response", torch.cat((re, im), dim=1), persistent=False)
            for name, window in (("synth", self.vocoder.synth_window), ("noise", self.vocoder.noise_window)):
                re, im = _analysis_kernels(window)
                self.register_buffer(f"{name}_analysis", torch.cat((re, im)), persistent=False)
                self.register_buffer(f"{name}_synthesis", _synthesis_kernel(window), persistent=False)
                prefix, steady = _envelope_rows(window)
                self.register_buffer(f"{name}_prefix", prefix[None], persistent=False)
                self.register_buffer(f"{name}_steady", steady[None], persistent=False)
            self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
            # Fixed deterministic noise table (16s @ 24kHz = 384k samples; tiled/sliced cleanly)
            # Use a compact 4096-sample deterministic prime-period noise table tiled to avoid bloating ONNX!
            gen = torch.Generator().manual_seed(20261129)
            self.register_buffer("noise_table", torch.randn(1, 16384, generator=gen), persistent=False)
            self.phase_steps = 1 << 24
        else:
            self.vocoder = Vocos1MHead(c)

    def _packed_filter(self, source, real, imaginary, name, fft, hop):
        samples = source.shape[1]
        padded = F.pad(source[:, None], (fft // 2, fft - hop))
        analysis = F.conv1d(padded, getattr(self, f"{name}_analysis"), stride=hop)
        s_real, s_imaginary = analysis.split(fft // 2 + 1, dim=1)
        real, imaginary = real.transpose(1, 2), imaginary.transpose(1, 2)
        product = torch.cat((s_real * real - s_imaginary * imaginary, s_real * imaginary + s_imaginary * real), dim=1)
        wave = F.conv_transpose1d(product, getattr(self, f"{name}_synthesis"), stride=hop, padding=fft // 2)[:, 0, :samples]
        steady = getattr(self, f"{name}_steady").expand(samples // hop - 1, -1)
        envelope = torch.cat((getattr(self, f"{name}_prefix"), steady)).reshape(1, -1)
        return wave / envelope

    def _packed_response(self, cepstrum, name, fft):
        amplitude, angle = (cepstrum @ getattr(self, f"{name}_response")).split(fft // 2 + 1, dim=-1)
        magnitude = torch.exp(amplitude.clamp(-14, 6))
        return magnitude * torch.cos(angle), magnitude * torch.sin(angle)

    def _pulses(self, f0):
        c = self.config
        knots = torch.log(f0.clamp_min(1.0))
        knots = torch.cat((knots, knots[:, -1:]), dim=1)
        low, high = knots[:, :-1, None], knots[:, 1:, None]
        frequency = torch.exp(low * (1 - self.ramp) + high * self.ramp)
        within = torch.cumsum(frequency / c.sample_rate, dim=2)
        whole_frame = within[:, :, -1]
        steps = torch.round((whole_frame - torch.floor(whole_frame)) * self.phase_steps).long()
        start = torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps
        cycles = within + start[:, :, None]
        theta = (2 * math.pi * (cycles - torch.floor(cycles))).reshape(1, -1)
        frequency = frequency.reshape(1, -1)
        harmonics = (c.harmonic_limit * c.sample_rate / frequency).clamp_min(1.0)
        whole = torch.floor(harmonics)
        denominator = 2 * torch.sin(theta / 2)
        tiny = denominator.abs() < 1e-6
        core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
        wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
        return wave * torch.sqrt(2.0 / harmonics)

    def _dsp_vocoder(self, hidden, f0, total):
        c = self.config
        v = self.vocoder
        last = total - 1
        # Harmonic branch
        h = v.harmonic(hidden)
        split = c.cep_causal + c.cep_anti
        steps = v.harmonic_steps
        sub = torch.minimum(torch.arange(steps * total + 2, device=hidden.device), steps * total - 1)
        here = torch.div(sub, steps, rounding_mode="floor")
        following = torch.minimum(torch.div(sub + 1, steps, rounding_mode="floor"), last)
        envelope = 0.5 * (h[..., :split].index_select(1, here) + h[..., :split].index_select(1, following))
        envelope = envelope * torch.cat((v.causal_lifter, v.anti_lifter))
        gain = h[..., split:].flatten(1).index_select(1, sub)[..., None]
        envelope = torch.cat((envelope[..., :1] + gain, envelope[..., 1:]), dim=-1)
        h_re, h_im = self._packed_response(envelope, "harmonic", c.synth_fft)
        # Noise branch
        n = v.noise(hidden)
        steps = v.noise_steps
        sub = torch.minimum(torch.arange(steps * total + 2, device=hidden.device), steps * total - 1)
        shape = n[..., :c.noise_cep].index_select(1, torch.div(sub, steps, rounding_mode="floor")) * v.noise_lifter
        gain = n[..., c.noise_cep:].flatten(1).index_select(1, sub)[..., None]
        shape = torch.cat((shape[..., :1] + gain, shape[..., 1:]), dim=-1)
        n_re, n_im = self._packed_response(shape, "noise", c.noise_fft)
        pulses = self._pulses(f0)
        # Deterministic noise via modular index into fixed table
        sample_idx = torch.remainder(torch.arange(c.hop * total, device=hidden.device), self.noise_table.shape[1])
        noise = self.noise_table.index_select(1, sample_idx)
        return (
            self._packed_filter(pulses, h_re, h_im, "synth", c.synth_fft, c.synth_hop)
            + self._packed_filter(noise, n_re, n_im, "noise", c.noise_fft, c.noise_hop)
        )

    def forward(self, phoneme_ids, tone_ids, syl_pos, speed, pitch_shift, pause):
        c = self.config
        x = self.phoneme_emb(phoneme_ids) + self.tone_emb(tone_ids) + self.syl_pos_emb(syl_pos)
        hidden = self.encoder(x, None)

        # Durations with pause scaling strictly on tone_id == 0 and cumulative rounding
        dur_out = self.duration(hidden, None)
        is_sil = tone_ids == 0
        raw_frames = (torch.exp(dur_out[..., 0].clamp(0.0, math.log1p(200.0))) - 1.0)
        # Keep random-weight benchmark durations realistic (~7 frames/token = ~4.5s for 60 tokens)
        raw_frames = raw_frames.clamp(min=2.0, max=20.0)
        scaled = torch.where(is_sil, raw_frames * pause, raw_frames) / speed
        present = (~is_sil) | (dur_out[..., 1] > 0)
        eff = torch.where(present, scaled, torch.zeros_like(scaled))
        # Cumulative rounding preserves total duration cleanly under speed scaling
        cum_ends = torch.round(eff.cumsum(1)).long()
        prev_ends = F.pad(cum_ends[:, :-1], (1, 0), value=0)
        durations = (cum_ends - prev_ends).clamp_min(0)
        durations = torch.where(~is_sil, durations.clamp_min(1), durations)

        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total, device=phoneme_ids.device)[None]
        index = _FrameOwners.apply(ends, frame)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1.0 - relative, torch.log1p(owned.to(hidden.dtype)) / 4.0), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])) + self.frame_position(features)

        prosody_hidden = self.prosody_stack(expanded, None)
        prosody = self.prosody_head(prosody_hidden)
        voiced = (prosody[..., 1] > 0).to(prosody.dtype)
        # pitch_shift is in semitones -> convert to log-F0
        shift_log = pitch_shift * (math.log(2.0) / 12.0)
        pitch = prosody[..., 0] + shift_log
        condition = torch.stack((pitch.clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = self.acoustic_stack(prosody_hidden + self.prosody_projection(condition), None)
        f0 = (c.pitch_reference_hz * torch.exp(pitch)).clamp(c.f0_min, c.f0_max)

        if c.vocoder_type == "dsp":
            audio = self._dsp_vocoder(acoustic, f0, total)
        else:
            audio = self.vocoder(acoustic)
        return audio, durations


def convert_weights_to_fp16_storage(src_path: Path, dst_path: Path, min_elems: int = 1024):
    """Store large FP32 weight initializers as FP16 with a Cast(FP16->FP32) node.
    All runtime computation stays native FP32 WASM SIMD while halving download size."""
    model = onnx.load(str(src_path))
    graph = model.graph
    converted = 0
    # Exclude DSP filter / noise buffers so signal processing stays exact FP32
    keep_fp32_substrings = ("analysis", "synthesis", "response", "noise_table", "prefix", "steady", "lifter", "ramp")
    new_inits = []
    cast_nodes = []
    rename_map = {}

    for init in graph.initializer:
        if (
            init.data_type == TensorProto.FLOAT
            and int(np.prod(init.dims)) >= min_elems
            and not any(s in init.name for s in keep_fp32_substrings)
        ):
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name = init.name + "_fp16"
            new_inits.append(numpy_helper.from_array(arr, name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT))
            converted += 1
        else:
            new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for node in reversed(cast_nodes):
        graph.node.insert(0, node)
    onnx.save(model, str(dst_path))
    return converted


def measure_sizes(path: Path) -> dict:
    raw = path.read_bytes()
    gz = gzip.compress(raw, compresslevel=9)
    br = brotli.compress(raw, quality=9)
    return {
        "raw_mb": round(len(raw) / 1e6, 2),
        "gzip_mb": round(len(gz) / 1e6, 2),
        "brotli_mb": round(len(br) / 1e6, 2),
    }


def bench_ort(onnx_path: Path, torch_model: nn.Module, inputs: tuple, runs: int = 15):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0

    names = ["phoneme_ids", "tone_ids", "syl_pos", "speed", "pitch_shift", "pause"]
    feed = {k: v.numpy() for k, v in zip(names, inputs)}

    # Parity vs PyTorch
    with torch.no_grad():
        pt_audio, pt_dur = torch_model(*inputs)
    ort_audio, ort_dur = sess.run(None, feed)
    max_diff = float(np.max(np.abs(pt_audio.numpy() - ort_audio)))
    dur_exact = bool(np.array_equal(pt_dur.numpy(), ort_dur))

    # Determinism check
    ort_audio2, _ = sess.run(None, feed)
    det_diff = float(np.max(np.abs(ort_audio - ort_audio2)))

    # Warmup + timed runs
    for _ in range(3):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        out_a, _ = sess.run(None, feed)
        times.append(time.perf_counter() - t)
    audio_sec = out_a.shape[1] / 24000.0
    med_ms = float(np.median(times) * 1000.0)
    rtf = (med_ms / 1000.0) / audio_sec

    # Collect unique ONNX op types
    m = onnx.load(str(onnx_path))
    ops = sorted({n.op_type for n in m.graph.node})
    return {
        "load_ms": round(load_ms, 1),
        "audio_sec": round(audio_sec, 2),
        "median_ms_1t_native": round(med_ms, 1),
        "rtf_1t_native": round(rtf, 4),
        "max_abs_diff_vs_pt": round(max_diff, 6),
        "dur_exact": dur_exact,
        "determinism_diff": det_diff,
        "op_count": len(ops),
        "has_dft": "DFT" in ops,
        "ops": ops,
    }


def main():
    out_dir = Path("/home/dat/data/code/viii/artifacts/spike_a")
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ViConfig(name="tinyvoca_vi_3m_dsp", acoustic_layers=2, vocoder_type="dsp"),
        ViConfig(name="tinyvoca_vi_4_5m_dsp", acoustic_layers=5, vocoder_type="dsp"),
        ViConfig(name="tinyvoca_vi_3m_vocos1m", acoustic_layers=2, vocoder_type="vocos_1m"),
    ]

    # Realistic 60-token test utterance (~15-20 Vietnamese syllables, ~3-4s audio)
    torch.manual_seed(42)
    T = 60
    phoneme_ids = torch.randint(5, 70, (1, T), dtype=torch.int64)
    tone_ids = torch.randint(1, 7, (1, T), dtype=torch.int64)
    tone_ids[0, [0, 20, 40, 59]] = 0
    syl_pos = torch.randint(0, 3, (1, T), dtype=torch.int64)
    syl_pos[0, [0, 20, 40, 59]] = 3
    inputs = (
        phoneme_ids,
        tone_ids,
        syl_pos,
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float32),
    )

    input_names = ["phoneme_ids", "tone_ids", "syl_pos", "speed", "pitch_shift", "pause"]
    output_names = ["audio", "durations"]
    dynamic_axes = {
        "phoneme_ids": {1: "tokens"},
        "tone_ids": {1: "tokens"},
        "syl_pos": {1: "tokens"},
        "audio": {1: "samples"},
        "durations": {1: "tokens"},
    }

    results = []
    for cfg in configs:
        torch.manual_seed(123)
        model = TinyVocaViExport(cfg).eval()
        # Give duration bias a realistic mean so random weights produce ~3.5s audio
        with torch.no_grad():
            model.duration.out.bias[0] = 2.0  # exp(2)-1 ~ 6.4 frames/token
            model.duration.out.bias[1] = 1.0
        n_params = sum(p.numel() for p in model.parameters())
        fp32_path = out_dir / f"{cfg.name}_fp32.onnx"
        fp16_path = out_dir / f"{cfg.name}_fp16store.onnx"

        with torch.no_grad():
            torch.onnx.export(
                model,
                inputs,
                str(fp32_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        n_conv = convert_weights_to_fp16_storage(fp32_path, fp16_path)

        for label, path in ((f"{cfg.name}_fp32", fp32_path), (f"{cfg.name}_fp16store", fp16_path)):
            sizes = measure_sizes(path)
            metrics = bench_ort(path, model, inputs)
            row = {"model": label, "params_m": round(n_params / 1e6, 2), **sizes, **metrics}
            results.append(row)
            print(
                f"{label:28s} | {row['params_m']:.2f}M | raw={row['raw_mb']:5.2f}MB br={row['brotli_mb']:5.2f}MB "
                f"| 1T={row['median_ms_1t_native']:5.1f}ms (RTF={row['rtf_1t_native']:.4f}, {row['audio_sec']:.2f}s) "
                f"| diff={row['max_abs_diff_vs_pt']:.5f} det={row['determinism_diff']} dft={row['has_dft']}"
            )

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Emit self-contained browser ORT-web WASM 1-thread benchmark page
    model_files = [f"{c.name}_fp16store.onnx" for c in configs] + [f"{c.name}_fp32.onnx" for c in configs]
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spike A: TinyVoca-Vi Browser WASM Benchmark</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 24px auto; padding: 0 16px; }}
  button {{ padding: 10px 18px; font-size: 16px; cursor: pointer; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; font-size: 14px; }}
  th {{ background: #f4f4f4; }}
  pre {{ background: #f8f8f8; padding: 12px; overflow: auto; }}
</style>
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.js"></script>
</head>
<body>
<h1>Spike A: TinyVoca-Vi ONNX Runtime Web (WASM 1-Thread)</h1>
<p id="ua"></p>
<p>Tests both a <b>short first chunk (25 tokens ≈ 1.8s)</b> for TTFA and a <b>full clause (60 tokens ≈ 4.3s)</b> for steady RTF.</p>
<button id="run">Run Benchmark</button>
<div id="status"></div>
<table>
  <thead>
    <tr><th>Model</th><th>Load + Warmup (ms)</th><th>Short Chunk (ms / audio s / RTF)</th><th>Clause (ms / audio s / RTF)</th><th>Status</th></tr>
  </thead>
  <tbody id="rows"></tbody>
</table>
<pre id="log"></pre>
<script>
const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.wasmPaths = ORT_CDN;
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

document.getElementById("ua").textContent = "User-Agent: " + navigator.userAgent;
const MODELS = {json.dumps(model_files)};
const logEl = document.getElementById("log");
const log = (s) => {{ logEl.textContent += s + "\\n"; }};

function makeInputs(T) {{
  const pid = BigInt64Array.from({{length: T}}, (_, i) => BigInt(5 + (i * 7) % 60));
  const tid = BigInt64Array.from({{length: T}}, (_, i) => BigInt((i === 0 || i === T - 1 || i % 20 === 0) ? 0 : (1 + (i % 6))));
  const pos = BigInt64Array.from({{length: T}}, (_, i) => BigInt((i === 0 || i === T - 1 || i % 20 === 0) ? 3 : (i % 3)));
  return {{
    phoneme_ids: new ort.Tensor("int64", pid, [1, T]),
    tone_ids: new ort.Tensor("int64", tid, [1, T]),
    syl_pos: new ort.Tensor("int64", pos, [1, T]),
    speed: new ort.Tensor("float32", new Float32Array([1.0]), [1]),
    pitch_shift: new ort.Tensor("float32", new Float32Array([0.0]), [1]),
    pause: new ort.Tensor("float32", new Float32Array([1.0]), [1]),
  }};
}}

async function timeRun(session, T, runs = 5) {{
  const feed = makeInputs(T);
  const times = [];
  let audioSec = 0;
  for (let i = 0; i < runs; i++) {{
    const t0 = performance.now();
    const out = await session.run(feed);
    times.push(performance.now() - t0);
    audioSec = out.audio.data.length / 24000;
  }}
  times.sort((a, b) => a - b);
  const med = times[Math.floor(times.length / 2)];
  return {{ med, audioSec, rtf: (med / 1000) / audioSec }};
}}

document.getElementById("run").onclick = async () => {{
  const tbody = document.getElementById("rows");
  tbody.innerHTML = "";
  logEl.textContent = "";
  for (const file of MODELS) {{
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${{file}}</td><td colspan="4">Running...</td>`;
    tbody.appendChild(tr);
    try {{
      const t0 = performance.now();
      const resp = await fetch(file);
      const buf = new Uint8Array(await resp.arrayBuffer());
      const session = await ort.InferenceSession.create(buf, {{ executionProviders: ["wasm"] }});
      await session.run(makeInputs(16)); // warm-up
      const loadMs = performance.now() - t0;
      const shortRes = await timeRun(session, 25, 5);
      const longRes = await timeRun(session, 60, 5);
      tr.innerHTML = `<td>${{file}}</td><td>${{loadMs.toFixed(0)}}</td>` +
        `<td>${{shortRes.med.toFixed(0)}} ms / ${{shortRes.audioSec.toFixed(2)}}s / <b>${{shortRes.rtf.toFixed(3)}}</b></td>` +
        `<td>${{longRes.med.toFixed(0)}} ms / ${{longRes.audioSec.toFixed(2)}}s / <b>${{longRes.rtf.toFixed(3)}}</b></td>` +
        `<td style="color:green">OK</td>`;
      log(`${{file}}: load=${{loadMs.toFixed(0)}}ms, short=${{shortRes.med.toFixed(0)}}ms (RTF=${{shortRes.rtf.toFixed(3)}}), clause=${{longRes.med.toFixed(0)}}ms (RTF=${{longRes.rtf.toFixed(3)}})`);
      await session.release();
    }} catch (e) {{
      tr.innerHTML = `<td>${{file}}</td><td colspan="3">-</td><td style="color:red">${{e.message}}</td>`;
      log(`${{file}} FAILED: ${{e.message}}`);
    }}
  }}
}};
</script>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"\nWrote {out_dir / 'results.json'} and {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
