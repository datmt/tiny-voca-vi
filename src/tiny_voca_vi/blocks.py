"""Core transformer, predictor, and ONNX iSTFT building blocks.

Adapted from n4ze3m/tiny-voca (Apache-2.0, Copyright Muhammed Nazeem).
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def length_mask(lengths: torch.Tensor, size: int | None = None) -> torch.Tensor:
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, channels: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, table: tuple[torch.Tensor, torch.Tensor]):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rotate(q, table),
            rotate(k, table),
            v,
            attn_mask=None if mask is None else mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, table: tuple[torch.Tensor, torch.Tensor]):
        if mask is None:
            x = x + self.dropout(self.attention(self.norm1(x), None, table))
            y = self.depthwise(self.norm2(x).transpose(1, 2)).transpose(1, 2)
            return x + self.dropout(self.project(self.dropout(F.gelu(self.expand(y)))))
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c, layers: int):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        out = self.norm(x)
        return out if mask is None else out * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c, outputs: int):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None):
        if mask is None:
            x = self.conv1(x.transpose(1, 2)).transpose(1, 2)
            x = self.drop(self.norm1(F.gelu(x)))
            x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
            return self.out(self.drop(self.norm2(F.gelu(x))))
        x = self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]


class _FrameOwners(torch.autograd.Function):
    """O(tokens + frames) length-regulator owner index for ONNX opset 16+."""

    @staticmethod
    def forward(ctx, ends, frame):
        zeros = torch.cat((torch.zeros_like(frame), ends.new_zeros((1, 1))), dim=1)
        counts = zeros.scatter_add(1, ends, torch.ones_like(ends))
        return counts.cumsum(1)[:, :-1]

    @staticmethod
    def symbolic(g, ends, frame):
        constant = lambda value: g.op("Constant", value_t=torch.tensor(value, dtype=torch.int64))
        zeros = g.op("ConstantOfShape", g.op("Shape", frame), value_t=torch.zeros(1, dtype=torch.int64))
        zeros = g.op("Concat", zeros, constant([[0]]), axis_i=1)
        ones = g.op("ConstantOfShape", g.op("Shape", ends), value_t=torch.ones(1, dtype=torch.int64))
        counts = g.op("ScatterElements", zeros, ends, ones, axis_i=1, reduction_s="add")
        owners = g.op("CumSum", counts, constant(1))
        return g.op("Slice", owners, constant([0]), constant([-1]), constant([1]))


def _analysis_kernels(window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fft = len(window)
    spectrum = torch.fft.rfft(torch.eye(fft, dtype=torch.float64) * window.double(), dim=-1)
    return spectrum.real.T[:, None].float().contiguous(), spectrum.imag.T[:, None].float().contiguous()


def _synthesis_kernel(window: torch.Tensor) -> torch.Tensor:
    fft = len(window)
    bins = fft // 2 + 1
    unit = torch.eye(bins, dtype=torch.complex128)
    real = torch.fft.irfft(unit, n=fft, dim=-1)
    imaginary = torch.fft.irfft(unit * 1j, n=fft, dim=-1)
    return (torch.cat((real, imaginary)) * window.double())[:, None].float().contiguous()


def _envelope_rows(window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    quarters = window.double().square().float().reshape(4, -1)
    w0, w1, w2, w3 = quarters.unbind()
    prefix = (w2 + w1) + w0
    return prefix, ((w3 + w2) + w1) + w0


def pulse_train(f0: torch.Tensor, sample_rate: int, hop: int, limit: float = 0.47, phase: torch.Tensor | None = None) -> torch.Tensor:
    """Band-limited pulse train [B, T*hop] with unit power for f0 [B, T] in Hz."""
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1.0 - weight) + knots[:, low + 1] * weight)
    theta = 2.0 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    if phase is not None:
        theta = theta + phase.double()[:, None]
    theta = torch.remainder(theta, 2.0 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2.0 * torch.sin(theta / 2.0)
    tiny = denominator.abs() < 1e-7
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
    wave = core + (harmonics - whole) * torch.cos((whole + 1.0) * theta)
    return (wave * torch.sqrt(2.0 / harmonics)).float()
