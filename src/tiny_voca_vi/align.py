"""Offline CTC forced alignment for Northern Vietnamese using Apache-2.0
facebook/wav2vec2-lv-60-espeak-cv-ft + acoustic silence pause assignment + bad-pause filter.
Adapted from Apache-2.0 n4ze3m/tiny-voca/src/tiny_voca/align.py.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from torchaudio.functional import forced_align
from transformers import AutoFeatureExtractor, AutoModelForCTC

from .g2p import ALIGNER_MAP, PHONE_SET, PUNCTUATION, TokenizedUtterance

ALIGNER_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
ALIGNER_RATE = 16000
ALIGNER_STRIDE = 320     # 20 ms at 16 kHz
ALIGNER_CENTER = 200     # 12.5 ms after frame start
PAUSING = (",", ".", "?", "!", ";", ":", "—")


@dataclass(frozen=True)
class AlignConfig:
    sample_rate: int = 24000
    hop: int = 256
    onset_offset_sec: float = -0.019
    min_pause_frames: int = 7       # ~75 ms
    bad_sp_pause_frames: int = 14   # ~150 ms unexpected pause on plain <sp> -> reject teacher clip
    silence_below_peak_db: float = 45.0
    silence_above_floor_db: float = 8.0
    silence_ceiling_below_peak_db: float = 30.0
    energy_window: int = 512


def frame_energy_db(wave: np.ndarray, hop: int, window: int = 512) -> np.ndarray:
    frames = len(wave) // hop
    padded = np.pad(np.asarray(wave, dtype=np.float64), (window // 2, window // 2))
    squares = np.concatenate(([0.0], np.cumsum(padded ** 2)))
    starts = np.arange(frames) * hop
    mean = (squares[starts + window] - squares[starts]) / window
    return 10.0 * np.log10(np.maximum(mean, 1e-12))


def silence_mask(level_db: np.ndarray, cfg: AlignConfig) -> np.ndarray:
    loud = np.percentile(level_db, 95)
    floor = np.percentile(level_db, 2)
    threshold = min(
        loud - cfg.silence_ceiling_below_peak_db,
        max(loud - cfg.silence_below_peak_db, floor + cfg.silence_above_floor_db),
    )
    return level_db < threshold


class VietnameseCTCAligner:
    def __init__(self, device: str = "cuda", cfg: AlignConfig = AlignConfig()):
        self.device = device
        self.cfg = cfg
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(ALIGNER_MODEL)
        self.model = AutoModelForCTC.from_pretrained(ALIGNER_MODEL).to(device).eval()
        vocab_path = hf_hub_download(ALIGNER_MODEL, "vocab.json")
        self.vocab: dict[str, int] = json.loads(open(vocab_path, encoding="utf-8").read())
        self.blank_id: int = int(self.vocab.get("<pad>", 0))
        # Validate every mapped IPA symbol exists in the aligner vocab
        missing = [ipa for seq in ALIGNER_MAP.values() for ipa in seq if ipa not in self.vocab]
        if missing:
            raise ValueError(f"ALIGNER_MAP contains symbols missing from {ALIGNER_MODEL}: {sorted(set(missing))}")

    @torch.inference_mode()
    def align_utterance(self, wave_24k: np.ndarray, utt: TokenizedUtterance) -> tuple[np.ndarray, dict]:
        """Return (durations[T] summing to frames, info dict). Raises ValueError on failed alignment."""
        cfg = self.cfg
        frames = math.ceil(len(wave_24k) / cfg.hop)
        wave_pad = np.pad(wave_24k, (0, frames * cfg.hop - len(wave_24k))).astype(np.float32)

        # Build expanded CTC label sequence + map back to utterance token index
        phone_token_indices: list[int] = []
        ctc_labels: list[int] = []
        token_label_counts: list[int] = []
        for idx, sym in enumerate(utt.symbols):
            if sym in PHONE_SET:
                phone_token_indices.append(idx)
                mapped = ALIGNER_MAP[sym]
                for ipa in mapped:
                    ctc_labels.append(self.vocab[ipa])
                token_label_counts.append(len(mapped))

        if not phone_token_indices:
            raise ValueError("no phonemes in utterance")

        # Run wav2vec2 CTC model at 16 kHz
        wav_16k = resample_poly(wave_pad, 2, 3).astype(np.float32)
        inputs = self.feature_extractor(wav_16k, sampling_rate=ALIGNER_RATE, return_tensors="pt")
        logits = self.model(inputs.input_values.to(self.device)).logits
        log_probs = torch.log_softmax(logits, dim=-1).cpu()  # [1, T_ctc, V]

        # Check length feasibility
        repeats = sum(1 for a, b in zip(ctc_labels[:-1], ctc_labels[1:]) if a == b)
        if log_probs.shape[1] < len(ctc_labels) + repeats:
            raise ValueError("audio too short for CTC phoneme sequence")

        path, scores = forced_align(
            log_probs,
            torch.tensor([ctc_labels], dtype=torch.long),
            blank=self.blank_id,
        )
        # Extract (first, last) emission span for each CTC label
        raw_spans: list[tuple[int, int]] = []
        prev = self.blank_id
        for t, lbl in enumerate(path[0].tolist()):
            if lbl != self.blank_id and (prev == self.blank_id or lbl != prev):
                raw_spans.append([t, t])
            elif lbl != self.blank_id:
                raw_spans[-1][1] = t
            prev = lbl
        if len(raw_spans) != len(ctc_labels):
            raise ValueError(f"CTC visited {len(raw_spans)}/{len(ctc_labels)} labels")

        # Collapse multi-IPA diphthongs (ɯə -> ɯ + ə, uə -> u + ə) back to one token span
        spans: list[tuple[int, int]] = []
        cursor = 0
        for cnt in token_label_counts:
            first = raw_spans[cursor][0]
            last = raw_spans[cursor + cnt - 1][1]
            spans.append((first, last))
            cursor += cnt

        # Assemble acoustic-frame durations (exact tiny-voca convention)
        level_db = frame_energy_db(wave_pad, cfg.hop, cfg.energy_window)
        silent = silence_mask(level_db, cfg)
        stride_sec = ALIGNER_STRIDE / ALIGNER_RATE
        emission = np.array([first for first, _ in spans], dtype=np.float64) * stride_sec
        seconds = np.arange(frames) * cfg.hop / cfg.sample_rate

        count = len(phone_token_indices)
        keep = np.clip(
            np.round((emission + ALIGNER_CENTER / ALIGNER_RATE) * cfg.sample_rate / cfg.hop).astype(np.int64),
            0,
            frames - 1,
        )
        for k in range(1, count):
            keep[k] = max(keep[k], keep[k - 1] + 1)
        if keep[-1] > frames - 1:
            raise ValueError("frames too short for phoneme count")

        starts = np.minimum(np.searchsorted(seconds, emission + cfg.onset_offset_sec, side="left"), keep)
        starts[0] = 0
        for k in range(1, count):
            starts[k] = max(starts[k], keep[k - 1] + 1)

        owner = np.empty(frames, dtype=np.int64)
        bounds = np.append(starts, frames)
        for k in range(count):
            owner[bounds[k] : bounds[k + 1]] = phone_token_indices[k]

        # Leading silence -> <bos> (0), trailing silence -> <eos> (len-1)
        quiet = np.flatnonzero(silent[: keep[0]])
        if quiet.size:
            owner[: quiet[-1] + 1] = 0
        quiet = np.flatnonzero(silent[keep[-1] + 1 :]) + keep[-1] + 1
        if quiet.size:
            owner[quiet[0] :] = len(utt.symbols) - 1

        # Interior silences -> assign to punctuation or <sp> between neighbouring phones
        bad_sp_pauses = []
        for k in range(count - 1):
            left, right = phone_token_indices[k], phone_token_indices[k + 1]
            if right == left + 1:
                continue
            quiet = np.flatnonzero(silent[keep[k] + 1 : keep[k + 1]]) + keep[k] + 1
            if quiet.size < cfg.min_pause_frames:
                continue
            group = list(range(left + 1, right))
            carrier = None
            for target_set in (PAUSING, PUNCTUATION, ("<sp>",)):
                for gi in group:
                    if utt.symbols[gi] in target_set:
                        carrier = gi
                        break
                if carrier is not None:
                    break
            if carrier is None:
                carrier = group[0]
            p_start, p_end = int(quiet[0]), int(quiet[-1]) + 1
            owner[p_start:p_end] = carrier
            if utt.symbols[carrier] == "<sp>" and (p_end - p_start) >= cfg.bad_sp_pause_frames:
                bad_sp_pauses.append((carrier, p_end - p_start))

        durations = np.bincount(owner, minlength=len(utt.symbols)).astype(np.int64)
        assert int(durations.sum()) == frames
        mean_score = float(scores[0].mean().item())
        return durations, {
            "frames": frames,
            "mean_ctc_logp": round(mean_score, 4),
            "bad_sp_pauses": bad_sp_pauses,
            "has_bad_sp_pause": len(bad_sp_pauses) > 0,
        }
