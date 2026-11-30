"""TinyVoca-Vi: End-to-end Northern Vietnamese TTS model (v0.1 single-voice Vocos & v0.2 multi-voice HN-Vocos).

Supports:
- Single or multi-voice (`n_voices >= 1`, e.g. 3 Northern female voices in v0.2)
- `vocoder_type="vocos"` (v0.1) or `"hn_vocos"` (v0.2 voicing-gated pitch-locked Harmonic-Vocos, zero hall echo)
- Clean zero-DFT ONNX opset-17 export with FP16 weight storage and deterministic controls.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import (
    Predictor,
    Stack,
    _FrameOwners,
    _analysis_kernels,
    _envelope_rows,
    _synthesis_kernel,
    length_mask,
    pulse_train,
)
from .g2p import SYMBOLS


@dataclass(frozen=True)
class ViModelConfig:
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    pitch_reference_hz: float = 200.0
    vocab_size: int = len(SYMBOLS)
    n_tones: int = 7        # 0=none, 1..6=ngang..nặng
    n_syl_pos: int = 4      # 0=onset, 1=medial/nucleus, 2=coda, 3=non-syllabic
    use_syl_pos: bool = True
    n_voices: int = 1       # 1 for v0.1; 3 for v0.2 (Mai Anh, Quỳnh Anh, Trúc Ly)
    voices: tuple[str, ...] = ("Mai Anh",)
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 2
    dropout: float = 0.1
    predictor_channels: int = 128
    # Waveform head: "vocos" (v0.1) or "hn_vocos" (v0.2 pitch-locked echo-free)
    vocoder_type: str = "vocos"
    vocos_dim: int = 224
    vocos_hidden: int = 448
    vocos_layers: int = 4
    vocos_fft: int = 1024
    harmonic_limit: float = 0.47
    max_tokens: int = 256
    max_frames: int = 1600
    mel_mean: float = -5.0
    mel_scale: float = 5.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["voices"] = list(self.voices)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ViModelConfig":
        data = dict(d)
        if "voices" in data:
            data["voices"] = tuple(data["voices"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


class VocosHead(nn.Module):
    """v0.1 ConvNeXt + iSTFT waveform head."""

    def __init__(self, c: ViModelConfig):
        super().__init__()
        self.fft = c.vocos_fft
        self.hop = c.hop
        self.bins = self.fft // 2 + 1
        dim, hidden = c.vocos_dim, c.vocos_hidden
        self.in_proj = nn.Conv1d(c.channels, dim, 7, padding=3)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "dw": nn.Conv1d(dim, dim, 7, padding=3, groups=dim),
                "norm": nn.LayerNorm(dim),
                "pw1": nn.Linear(dim, hidden),
                "pw2": nn.Linear(hidden, dim),
            })
            for _ in range(c.vocos_layers)
        ])
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.bins * 2)
        self.register_buffer("window", torch.hann_window(self.fft), persistent=False)
        spec_mask = torch.ones(1, self.bins, 1, dtype=torch.float32)
        spec_mask[:, 0, :] = 0.0   # 0 Hz DC (prevents end-of-utterance step pop)
        spec_mask[:, 1, :] = 0.0   # ~23 Hz infrasonic rumble
        spec_mask[:, -1, :] = 0.0  # Nyquist alias bin
        self.register_buffer("spec_mask", spec_mask, persistent=False)

    def predict_spec(self, hidden: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if mask is not None:
            hidden = hidden * mask[..., None]
        x = self.in_proj(hidden.transpose(1, 2))
        for blk in self.blocks:
            res = x
            y = blk["dw"](x).transpose(1, 2)
            y = blk["pw2"](F.gelu(blk["pw1"](blk["norm"](y)))).transpose(1, 2)
            x = res + y
            if mask is not None:
                x = x * mask[:, None, :]
        spec = self.head(self.final_norm(x.transpose(1, 2))).float()
        log_mag, phase = spec.split(self.bins, dim=-1)
        mag = torch.exp(log_mag.clamp(-10.0, 5.0))
        return mag, phase

    def forward(self, hidden: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor | None = None, **_kw) -> torch.Tensor:
        samples = hidden.shape[1] * self.hop
        mag, phase = self.predict_spec(hidden, mask)
        complex_spec = torch.polar(mag, phase).transpose(1, 2)
        complex_spec = F.pad(complex_spec, (0, 1), mode="replicate")
        wave = torch.istft(complex_spec, self.fft, self.hop, window=self.window, center=True, length=samples)
        audible = torch.arange(samples, device=hidden.device)[None] < (lengths * self.hop)[:, None]
        return wave * audible


class HNVocosHead(nn.Module):
    """v0.2 Voicing-Gated Pitch-Locked Harmonic-Conditioned Vocos:
    - Generates band-limited pulse_train(f0) gated by interpolated voicing probability
      (shuts off cleanly on silence & unvoiced fricatives s/x/t/ch).
    - Conditions ConvNeXt on the harmonic STFT and predicts:
      (1) complex harmonic filter multiplying (H_re, H_im) -> locked phase, zero hall echo
      (2) additive unvoiced residual STFT -> zero static on r/s/x fricatives."""

    def __init__(self, c: ViModelConfig):
        super().__init__()
        self.fft = c.vocos_fft
        self.hop = c.hop
        self.bins = self.fft // 2 + 1
        self.sample_rate = c.sample_rate
        self.harmonic_limit = c.harmonic_limit
        dim, hidden = c.vocos_dim, c.vocos_hidden

        self.in_proj = nn.Conv1d(c.channels, dim, 7, padding=3)
        self.harm_proj = nn.Conv1d(self.bins * 2, dim, 1)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "dw": nn.Conv1d(dim, dim, 7, padding=3, groups=dim),
                "norm": nn.LayerNorm(dim),
                "pw1": nn.Linear(dim, hidden),
                "pw2": nn.Linear(hidden, dim),
            })
            for _ in range(c.vocos_layers)
        ])
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.bins * 4)
        nn.init.zeros_(self.head.bias)
        self.head.bias.data[: self.bins] = -1.5
        self.head.bias.data[2 * self.bins : 3 * self.bins] = -4.0

        self.register_buffer("window", torch.hann_window(self.fft), persistent=False)
        spec_mask = torch.ones(1, self.bins, 1, dtype=torch.float32)
        spec_mask[:, 0, :] = 0.0   # 0 Hz DC (prevents end-of-utterance step pop)
        spec_mask[:, 1, :] = 0.0   # ~23 Hz infrasonic rumble
        spec_mask[:, -1, :] = 0.0  # Nyquist alias bin
        self.register_buffer("spec_mask", spec_mask, persistent=False)

    def _upsample_gate(self, voicing: torch.Tensor) -> torch.Tensor:
        """Linearly upsample frame-level voicing prob [B, T] to sample-level [B, T*hop]."""
        v = voicing.float()
        knots = torch.cat((v, v[:, -1:]), dim=1)  # [B, T+1]
        ramp = torch.arange(self.hop, device=v.device, dtype=torch.float32) / self.hop
        return (knots[:, :-1, None] * (1.0 - ramp) + knots[:, 1:, None] * ramp).reshape(v.shape[0], -1)

    def forward(
        self,
        hidden: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor | None = None,
        f0: torch.Tensor | None = None,
        voicing_prob: torch.Tensor | None = None,
        phase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = hidden.shape[1]
        samples = T * self.hop
        audible = torch.arange(samples, device=hidden.device)[None] < (lengths * self.hop)[:, None]
        # Hold last real pitch value through padding
        last = (lengths - 1).clamp_min(0)[:, None]
        f0_clean = f0.float().gather(1, torch.minimum(torch.arange(T, device=f0.device)[None], last))
        pulses = pulse_train(f0_clean, self.sample_rate, self.hop, self.harmonic_limit, phase)
        if voicing_prob is not None:
            pulses = pulses * self._upsample_gate(voicing_prob)
        pulses = pulses * audible

        h_spec = torch.stft(pulses.float(), self.fft, self.hop, window=self.window, center=True, pad_mode="constant", return_complex=True)[..., :T]
        h_re, h_im = h_spec.real, h_spec.imag
        h_feat = torch.cat((h_re, h_im), dim=1) * 0.05

        if mask is not None:
            hidden = hidden * mask[..., None]
        x = self.in_proj(hidden.transpose(1, 2)) + self.harm_proj(h_feat.to(hidden.dtype))
        if mask is not None:
            x = x * mask[:, None, :]
        for blk in self.blocks:
            res = x
            y = blk["dw"](x).transpose(1, 2)
            y = blk["pw2"](F.gelu(blk["pw1"](blk["norm"](y)))).transpose(1, 2)
            x = res + y
            if mask is not None:
                x = x * mask[:, None, :]

        out = self.head(self.final_norm(x.transpose(1, 2))).float()
        m_lm, m_ph, r_lm, r_ph = out.split(self.bins, dim=-1)
        m_mag = torch.exp(m_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        m_ph = m_ph.transpose(1, 2)
        f_re, f_im = m_mag * torch.cos(m_ph), m_mag * torch.sin(m_ph)
        v_re = h_re * f_re - h_im * f_im
        v_im = h_re * f_im + h_im * f_re

        r_mag = torch.exp(r_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        r_ph = r_ph.transpose(1, 2)
        tot_re = (v_re + r_mag * torch.cos(r_ph)) * self.spec_mask
        tot_im = (v_im + r_mag * torch.sin(r_ph)) * self.spec_mask

        c_spec = F.pad(torch.complex(tot_re, tot_im), (0, 1), mode="replicate")
        wave = torch.istft(c_spec, self.fft, self.hop, window=self.window, center=True, length=samples)
        return wave * audible


# Minimum frames (10.67 ms each) for punctuation inside an utterance; teacher voices often skip these pauses.
MIN_PAUSE_FRAMES = {",": 15, ":": 17, ";": 19, "—": 19, ".": 28, "?": 28, "!": 28}


def min_pause_table() -> torch.Tensor:
    t = torch.zeros(len(SYMBOLS))
    for s, f in MIN_PAUSE_FRAMES.items():
        t[SYMBOLS.index(s)] = f
    return t


class TinyVocaVi(nn.Module):
    def __init__(self, c: ViModelConfig = ViModelConfig()):
        super().__init__()
        self.config = c
        self.phoneme_emb = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.tone_emb = nn.Embedding(c.n_tones, c.channels)
        self.syl_pos_emb = nn.Embedding(c.n_syl_pos, c.channels) if c.use_syl_pos else None
        self.voice_enc = nn.Embedding(c.n_voices, c.channels) if c.n_voices > 1 else None
        self.voice_pros = nn.Embedding(c.n_voices, c.channels) if c.n_voices > 1 else None

        self.encoder = Stack(c, c.encoder_layers)
        self.duration = Predictor(c, 2)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = HNVocosHead(c) if c.vocoder_type == "hn_vocos" else VocosHead(c)

    def frequency(self, log_f0: torch.Tensor) -> torch.Tensor:
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def encode(
        self,
        phoneme_ids: torch.Tensor,
        tone_ids: torch.Tensor,
        syl_pos: torch.Tensor,
        lengths: torch.Tensor,
        voice_ids: torch.Tensor | None = None,
    ):
        mask = length_mask(lengths, phoneme_ids.shape[1])
        x = self.phoneme_emb(phoneme_ids) + self.tone_emb(tone_ids)
        if self.syl_pos_emb is not None:
            x = x + self.syl_pos_emb(syl_pos)
        if self.voice_enc is not None:
            if voice_ids is None:
                voice_ids = torch.zeros(phoneme_ids.shape[0], dtype=torch.long, device=phoneme_ids.device)
            x = x + self.voice_enc(voice_ids)[:, None, :]
        x = x * mask[..., None]
        return self.encoder(x, mask), mask

    def expand(self, hidden: torch.Tensor, durations: torch.Tensor, token_mask: torch.Tensor, voice_ids: torch.Tensor | None = None):
        lengths = durations.sum(1)
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1.0 - relative, torch.log1p(owned.to(hidden.dtype)) / 4.0), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])) + self.frame_position(features)
        if self.voice_pros is not None:
            if voice_ids is None:
                voice_ids = torch.zeros(hidden.shape[0], dtype=torch.long, device=hidden.device)
            expanded = expanded + self.voice_pros(voice_ids)[:, None, :]
        return expanded * mask[..., None], mask, lengths

    def predict_prosody(self, frames: torch.Tensor, frame_mask: torch.Tensor):
        h = self.prosody_stack(frames, frame_mask)
        return h, self.prosody_head(h) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(pred: torch.Tensor) -> torch.Tensor:
        return torch.stack((
            pred[..., 0].clamp(-2.0, 1.5),
            (pred[..., 1] > 0).to(pred.dtype),
            pred[..., 2].clamp(-4.5, 3.0),
        ), dim=-1)

    def decode(self, prosody_hidden: torch.Tensor, condition: torch.Tensor, frame_mask: torch.Tensor):
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def predict_durations(self, hidden: torch.Tensor, mask: torch.Tensor, tone_ids: torch.Tensor, speed: float = 1.0, pause: float = 1.0):
        out = self.duration(hidden, mask).float()
        is_sil = tone_ids == 0
        raw = torch.expm1(out[..., 0].clamp(0.0, math.log1p(250.0)))
        scaled = torch.where(is_sil, raw * pause, raw) / speed
        present = (~is_sil) | (out[..., 1] > 0.0)
        eff = torch.where(present & mask, scaled, torch.zeros_like(scaled))
        cum = torch.round(eff.cumsum(1)).long()
        prev = F.pad(cum[:, :-1], (1, 0), value=0)
        durs = (cum - prev).clamp_min(0)
        durs = torch.where((~is_sil) & mask, durs.clamp_min(1), durs) * mask
        return durs

    @torch.inference_mode()
    def synthesize(
        self,
        phoneme_ids: torch.Tensor,
        tone_ids: torch.Tensor,
        syl_pos: torch.Tensor,
        lengths: torch.Tensor,
        voice_ids: torch.Tensor | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pause: float = 1.0,
    ):
        hidden, token_mask = self.encode(phoneme_ids, tone_ids, syl_pos, lengths, voice_ids)
        durations = self.predict_durations(hidden, token_mask, tone_ids, speed=speed, pause=pause)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, token_mask, voice_ids)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        if pitch_shift != 0.0:
            shift_log = pitch_shift * (math.log(2.0) / 12.0)
            prosody = torch.cat((prosody[..., :1] + shift_log, prosody[..., 1:]), dim=-1) * frame_mask[..., None]
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)
        f0 = self.frequency(prosody[..., 0])
        v_prob = torch.sigmoid(prosody[..., 1])
        wave = self.vocoder(acoustic, frame_lengths, frame_mask, f0=f0, voicing_prob=v_prob)
        return wave, durations, frame_lengths


def _istft_envelope_rows(window: torch.Tensor, hop: int) -> tuple[torch.Tensor, torch.Tensor]:
    fft = len(window)
    overlap = fft // hop
    if overlap == 4:
        return _envelope_rows(window)
    if overlap == 2:
        halves = window.double().square().float().reshape(2, hop)
        steady = halves[0] + halves[1]
        return steady, steady
    raise ValueError(f"Unsupported iSTFT overlap factor {overlap} (fft={fft}, hop={hop})")


class TinyVocaViExportable(nn.Module):
    """Single-utterance ONNX wrapper (zero DFT ops, float32-safe phase accumulator)."""

    def __init__(self, model: TinyVocaVi, min_pause: bool = False):
        super().__init__()
        self.model = model
        self.register_buffer("min_pause", min_pause_table() if min_pause else None, persistent=False)
        c = model.config
        window = model.vocoder.window
        self.register_buffer("synth_kernel", _synthesis_kernel(window), persistent=False)
        prefix, steady = _istft_envelope_rows(window, c.hop)
        self.register_buffer("env_prefix", prefix[None], persistent=False)
        self.register_buffer("env_steady", steady[None], persistent=False)
        if c.vocoder_type == "hn_vocos":
            re_k, im_k = _analysis_kernels(window)
            self.register_buffer("analysis_kernel", torch.cat((re_k, im_k)), persistent=False)
            self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
            self.phase_steps = 1 << 24

    def _pulses_onnx(self, f0: torch.Tensor) -> torch.Tensor:
        c = self.model.config
        knots = torch.log(f0.clamp_min(1.0))
        knots = torch.cat((knots, knots[:, -1:]), dim=1)
        low, high = knots[:, :-1, None], knots[:, 1:, None]
        freq = torch.exp(low * (1.0 - self.ramp) + high * self.ramp)
        within = torch.cumsum(freq / c.sample_rate, dim=2)
        whole_frame = within[:, :, -1]
        steps = torch.round((whole_frame - torch.floor(whole_frame)) * self.phase_steps).long()
        start = torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps
        cycles = within + start[:, :, None]
        theta = (2.0 * math.pi * (cycles - torch.floor(cycles))).reshape(1, -1)
        freq = freq.reshape(1, -1)
        harmonics = (c.harmonic_limit * c.sample_rate / freq).clamp_min(1.0)
        whole = torch.floor(harmonics)
        denom = 2.0 * torch.sin(theta / 2.0)
        tiny = denom.abs() < 1e-6
        core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denom), denom) - 0.5)
        wave = core + (harmonics - whole) * torch.cos((whole + 1.0) * theta)
        return wave * torch.sqrt(2.0 / harmonics)

    def _hn_vocos_onnx(self, acoustic: torch.Tensor, f0: torch.Tensor, voicing_prob: torch.Tensor, total) -> torch.Tensor:
        v = self.model.vocoder
        c = self.model.config
        samples = total * c.hop
        pulses = self._pulses_onnx(f0)
        # Upsample voicing gate linearly [1, T] -> [1, T*hop]
        v_knots = torch.cat((voicing_prob, voicing_prob[:, -1:]), dim=1)
        v_gate = (v_knots[:, :-1, None] * (1.0 - self.ramp) + v_knots[:, 1:, None] * self.ramp).reshape(1, -1)
        pulses = pulses * v_gate

        padded = F.pad(pulses[:, None], (v.fft // 2, v.fft // 2))
        analysis = F.conv1d(padded, self.analysis_kernel, stride=c.hop)[:, :, :total]
        h_re, h_im = analysis.split(v.bins, dim=1)

        x = v.in_proj(acoustic.transpose(1, 2)) + v.harm_proj(analysis * 0.05)
        for blk in v.blocks:
            res = x
            y = blk["dw"](x).transpose(1, 2)
            y = blk["pw2"](F.gelu(blk["pw1"](blk["norm"](y)))).transpose(1, 2)
            x = res + y
        out = v.head(v.final_norm(x.transpose(1, 2)))
        m_lm, m_ph, r_lm, r_ph = out.split(v.bins, dim=-1)
        m_mag = torch.exp(m_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        m_ph = m_ph.transpose(1, 2)
        f_re, f_im = m_mag * torch.cos(m_ph), m_mag * torch.sin(m_ph)
        v_re = h_re * f_re - h_im * f_im
        v_im = h_re * f_im + h_im * f_re

        r_mag = torch.exp(r_lm.clamp(-12.0, 4.0)).transpose(1, 2)
        r_ph = r_ph.transpose(1, 2)
        tot_re = (v_re + r_mag * torch.cos(r_ph)) * v.spec_mask
        tot_im = (v_im + r_mag * torch.sin(r_ph)) * v.spec_mask

        stacked = F.pad(torch.cat((tot_re, tot_im), dim=1), (0, 1), mode="replicate")
        wave = F.conv_transpose1d(stacked, self.synth_kernel, stride=c.hop, padding=v.fft // 2)[:, 0, :samples]
        steady = self.env_steady.expand(total - 1, -1)
        envelope = torch.cat((self.env_prefix, steady)).reshape(1, -1)
        return wave / envelope

    def forward(self, phoneme_ids, tone_ids, syl_pos, voice_id, speed, pitch_shift, pause, stress=None):
        """stress: optional [1, tokens, 3] = duration factor, pitch offset (semitones), energy offset; neutral is (1, 0, 0)."""
        m = self.model
        c = m.config
        x = m.phoneme_emb(phoneme_ids) + m.tone_emb(tone_ids)
        if m.syl_pos_emb is not None:
            x = x + m.syl_pos_emb(syl_pos)
        if m.voice_enc is not None:
            x = x + m.voice_enc(voice_id)[:, None, :]
        hidden = m.encoder(x, None)

        dur_out = m.duration(hidden, None)
        is_sil = tone_ids == 0
        raw = torch.exp(dur_out[..., 0].clamp(0.0, math.log1p(250.0))) - 1.0
        scaled = torch.where(is_sil, raw * pause, raw) / speed
        if stress is not None:
            scaled = scaled * stress[..., 0]
        present = (~is_sil) | (dur_out[..., 1] > 0.0)
        eff = torch.where(present, scaled, torch.zeros_like(scaled))
        cum = torch.round(eff.cumsum(1)).long()
        prev = F.pad(cum[:, :-1], (1, 0), value=0)
        durations = (cum - prev).clamp_min(0)
        durations = torch.where(~is_sil, durations.clamp_min(1), durations)
        if self.min_pause is not None:  # every mark except the final one
            floor = torch.round(self.min_pause[phoneme_ids] * pause / speed).long()
            inner = torch.cat((torch.ones_like(floor[:, 2:]), torch.zeros_like(floor[:, :2])), dim=1)
            durations = torch.maximum(durations, floor * inner)

        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total, device=phoneme_ids.device)[None]
        index = _FrameOwners.apply(ends, frame)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1.0 - relative, torch.log1p(owned.to(hidden.dtype)) / 4.0), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])) + m.frame_position(features)
        if m.voice_pros is not None:
            expanded = expanded + m.voice_pros(voice_id)[:, None, :]

        prosody_hidden = m.prosody_stack(expanded, None)
        prosody = m.prosody_head(prosody_hidden)
        shift_log = pitch_shift * (math.log(2.0) / 12.0)
        pitch, energy = prosody[..., 0] + shift_log, prosody[..., 2]
        if stress is not None:  # smoothed over 7 frames (75 ms) so syllable edges do not step
            offs = stress[..., 1:].gather(1, index[..., None].expand(-1, -1, 2)).transpose(1, 2)
            offs = F.avg_pool1d(F.pad(offs, (3, 3), mode="replicate"), 7, stride=1)
            pitch = pitch + offs[:, 0] * (math.log(2.0) / 12.0)
            energy = energy + offs[:, 1]
        voiced = (prosody[..., 1] > 0.0).to(prosody.dtype)
        condition = torch.stack((pitch.clamp(-2.0, 1.5), voiced, energy.clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(prosody_hidden + m.prosody_projection(condition), None)

        if c.vocoder_type == "hn_vocos":
            f0 = (c.pitch_reference_hz * torch.exp(pitch)).clamp(c.f0_min, c.f0_max)
            v_prob = torch.sigmoid(prosody[..., 1])
            return self._hn_vocos_onnx(acoustic, f0, v_prob, total), durations

        mag, phase = m.vocoder.predict_spec(acoustic, None)
        real = (mag * torch.cos(phase)).transpose(1, 2)
        imag = (mag * torch.sin(phase)).transpose(1, 2)
        stacked = F.pad(torch.cat((real, imag), dim=1), (0, 1), mode="replicate")
        samples = total * c.hop
        wave = F.conv_transpose1d(stacked, self.synth_kernel, stride=c.hop, padding=c.vocos_fft // 2)[:, 0, :samples]
        steady = self.env_steady.expand(total - 1, -1)
        envelope = torch.cat((self.env_prefix, steady)).reshape(1, -1)
        return wave / envelope, durations
