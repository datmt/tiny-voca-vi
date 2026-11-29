"""TinyVoca-Vi: End-to-end single-speaker Northern Vietnamese TTS model
(FastSpeech 2 / tiny-voca RoPE backbone + frame-level F0/voicing/energy + Vocos-1M iSTFT head)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import Predictor, Stack, _FrameOwners, _envelope_rows, _synthesis_kernel, length_mask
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
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 2
    dropout: float = 0.1
    predictor_channels: int = 128
    # Vocos-1M iSTFT head (Spike B0 winner: zero static noise, ~94x RT native 1T, zero DFT ONNX ops)
    vocos_dim: int = 224
    vocos_hidden: int = 448
    vocos_layers: int = 4
    vocos_fft: int = 1024
    max_tokens: int = 256
    max_frames: int = 1600
    mel_mean: float = -5.0
    mel_scale: float = 5.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ViModelConfig":
        return cls(**d)


class VocosHead(nn.Module):
    """Compact ~1.0M-param ConvNeXt + iSTFT waveform head (training uses torch.istft;
    ONNX export swaps in exact fixed-kernel conv_transpose1d with zero DFT ops)."""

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

    def forward(self, hidden: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        samples = hidden.shape[1] * self.hop
        mag, phase = self.predict_spec(hidden, mask)
        complex_spec = torch.polar(mag, phase).transpose(1, 2)
        complex_spec = F.pad(complex_spec, (0, 1), mode="replicate")
        wave = torch.istft(complex_spec, self.fft, self.hop, window=self.window, center=True, length=samples)
        audible = torch.arange(samples, device=hidden.device)[None] < (lengths * self.hop)[:, None]
        return wave * audible


class TinyVocaVi(nn.Module):
    def __init__(self, c: ViModelConfig = ViModelConfig()):
        super().__init__()
        self.config = c
        self.phoneme_emb = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.tone_emb = nn.Embedding(c.n_tones, c.channels)
        self.syl_pos_emb = nn.Embedding(c.n_syl_pos, c.channels) if c.use_syl_pos else None
        self.encoder = Stack(c, c.encoder_layers)
        # Per-token: [log(1 + frames), has_pause_logit]
        self.duration = Predictor(c, 2)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        # Per-frame: [log(F0 / 200), voicing_logit, norm_log_rms]
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = VocosHead(c)

    def encode(self, phoneme_ids: torch.Tensor, tone_ids: torch.Tensor, syl_pos: torch.Tensor, lengths: torch.Tensor):
        mask = length_mask(lengths, phoneme_ids.shape[1])
        x = self.phoneme_emb(phoneme_ids) + self.tone_emb(tone_ids)
        if self.syl_pos_emb is not None:
            x = x + self.syl_pos_emb(syl_pos)
        x = x * mask[..., None]
        return self.encoder(x, mask), mask

    def expand(self, hidden: torch.Tensor, durations: torch.Tensor, token_mask: torch.Tensor):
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
        # Cumulative rounding preserves global rhythm cleanly across speed settings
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
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pause: float = 1.0,
    ):
        hidden, token_mask = self.encode(phoneme_ids, tone_ids, syl_pos, lengths)
        durations = self.predict_durations(hidden, token_mask, tone_ids, speed=speed, pause=pause)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, token_mask)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        if pitch_shift != 0.0:
            shift_log = pitch_shift * (math.log(2.0) / 12.0)
            prosody = torch.cat((prosody[..., :1] + shift_log, prosody[..., 1:]), dim=-1) * frame_mask[..., None]
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)
        wave = self.vocoder(acoustic, frame_lengths, frame_mask)
        return wave, durations, frame_lengths


def _istft_envelope_rows(window: torch.Tensor, hop: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact overlap-add squared-window envelope for conv_transpose1d(padding=fft//2)
    with 1 replicated trailing frame, supporting both 2x (512/256) and 4x (1024/256) overlap."""
    fft = len(window)
    overlap = fft // hop
    if overlap == 4:
        return _envelope_rows(window)
    if overlap == 2:
        # With padding=fft//2=hop and 1 trailing frame, every hop [0..total-1] receives
        # both halves of the squared Hann window: w[hop:]^2 + w[:hop]^2.
        halves = window.double().square().float().reshape(2, hop)
        steady = halves[0] + halves[1]
        return steady, steady
    raise ValueError(f"Unsupported iSTFT overlap factor {overlap} (fft={fft}, hop={hop})")


class TinyVocaViExportable(nn.Module):
    """Single-utterance ONNX wrapper with fixed-kernel conv_transpose1d iSTFT (zero DFT ops)."""

    def __init__(self, model: TinyVocaVi):
        super().__init__()
        self.model = model
        window = model.vocoder.window
        self.register_buffer("synth_kernel", _synthesis_kernel(window), persistent=False)
        prefix, steady = _istft_envelope_rows(window, model.config.hop)
        self.register_buffer("env_prefix", prefix[None], persistent=False)
        self.register_buffer("env_steady", steady[None], persistent=False)

    def forward(self, phoneme_ids, tone_ids, syl_pos, speed, pitch_shift, pause):
        m = self.model
        c = m.config
        x = m.phoneme_emb(phoneme_ids) + m.tone_emb(tone_ids)
        if m.syl_pos_emb is not None:
            x = x + m.syl_pos_emb(syl_pos)
        hidden = m.encoder(x, None)

        dur_out = m.duration(hidden, None)
        is_sil = tone_ids == 0
        raw = torch.exp(dur_out[..., 0].clamp(0.0, math.log1p(250.0))) - 1.0
        scaled = torch.where(is_sil, raw * pause, raw) / speed
        present = (~is_sil) | (dur_out[..., 1] > 0.0)
        eff = torch.where(present, scaled, torch.zeros_like(scaled))
        cum = torch.round(eff.cumsum(1)).long()
        prev = F.pad(cum[:, :-1], (1, 0), value=0)
        durations = (cum - prev).clamp_min(0)
        durations = torch.where(~is_sil, durations.clamp_min(1), durations)

        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total, device=phoneme_ids.device)[None]
        index = _FrameOwners.apply(ends, frame)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1.0 - relative, torch.log1p(owned.to(hidden.dtype)) / 4.0), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])) + m.frame_position(features)

        prosody_hidden = m.prosody_stack(expanded, None)
        prosody = m.prosody_head(prosody_hidden)
        shift_log = pitch_shift * (math.log(2.0) / 12.0)
        pitch = prosody[..., 0] + shift_log
        voiced = (prosody[..., 1] > 0.0).to(prosody.dtype)
        condition = torch.stack((pitch.clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(prosody_hidden + m.prosody_projection(condition), None)

        mag, phase = m.vocoder.predict_spec(acoustic, None)
        real = (mag * torch.cos(phase)).transpose(1, 2)
        imag = (mag * torch.sin(phase)).transpose(1, 2)
        stacked = F.pad(torch.cat((real, imag), dim=1), (0, 1), mode="replicate")
        samples = total * c.hop
        wave = F.conv_transpose1d(stacked, self.synth_kernel, stride=c.hop, padding=c.vocos_fft // 2)[:, 0, :samples]
        steady = self.env_steady.expand(total - 1, -1)
        envelope = torch.cat((self.env_prefix, steady)).reshape(1, -1)
        return wave / envelope, durations
