# TinyVoca-Vi (v0.1)

Ultra-lightweight (**4.5M–4.66M parameters**, **8.7–10 MB Brotli**, **24 kHz mono**) Northern Vietnamese Text-to-Speech running **100% client-side in the browser** via single-thread ONNX Runtime Web (WASM SIMD)—no backend, no Python at runtime, works offline after first load.

- **Live Browser Demo (GitHub Pages):** [datmt.github.io/tiny-voca-vi](https://datmt.github.io/tiny-voca-vi/)
- **Live Browser Demo (Hugging Face Space):** [huggingface.co/spaces/datmt24/tiny-voca-vi](https://huggingface.co/spaces/datmt24/tiny-voca-vi)
- **Pretrained weights (Apache-2.0):** [huggingface.co/datmt24/tiny-voca-vi](https://huggingface.co/datmt24/tiny-voca-vi)
- **Design docs:** [prd.md](prd.md) · [architecture.md](architecture.md)

---

## Highlights (v0.1)

- **Zero-dependency `< 12 KB` Vietnamese G2P (`web/g2p.js` & `src/tiny_voca_vi/g2p.py`):** Rule-based Northern (*miền Bắc*) orthographic G2P + normalizer (numbers, decimals, `%`, dates, VND) with bit-for-bit Python/JS parity and zero binary dictionary download.
- **Fast on 1 CPU thread:** `RTF ≈ 0.0086–0.0098` (~100–116× real time on native 1-thread ARM64), ~3 s cold start on Android over local Wi-Fi with fast interactive synthesis.
- **Zero `DFT` ONNX ops:** Vocos iSTFT head exported as fixed `conv_transpose1d` kernels + FP16 weight storage (`Cast(FP16→FP32)` compute) for full WASM SIMD compatibility.
- **Deterministic controls:** `speed` (`0.7–1.5×`), `pitchShift` (`-4` to `+4` semitones), and `pause` (`0.5–2.0×`) directly inside the ONNX graph.
- **Vietnamese-aware clause chunking:** Splits on real punctuation and syntactic function-word boundaries so 2-syllable compounds (*ủng hộ*, *tổ chức*, *thành công*) are never chopped in half.

---

## v0.1 Benchmarks (Trained on 4.1 h Clean `Mai Anh` Audio)

Evaluated free-running from raw Vietnamese text with `vinai/PhoWhisper-medium` (diacritics kept):

| Variant | Params | ONNX FP16 (Raw / Brotli) | Native 1T RTF | General CER (20 sents) | Minimal-Pair Tone Acc (48 pairs) |
|---|---:|---:|---:|---:|---:|
| **`v0.1-1024`** (4× overlap iSTFT) | 4.66M | `13.84 MB` / `9.99 MB` | `0.0098` (~102× RT) | **`0.00%`** | **`79.2%`** (ref `89.6%`) |
| **`v0.1-512`** (2× overlap iSTFT) | 4.55M | `10.46 MB` / `8.74 MB` | `0.0086` (~116× RT) | `0.20%` | `70.8%` (ref `89.6%`) |

*(Teacher reference `VieNeu-TTS v3 Turbo` — `Mai Anh`: `0.07%` general CER, `89.6%` carrier minimal-pair tone accuracy.)*

---

## Quick Start: Run the Browser Demo

```bash
git clone https://github.com/datmt/tiny-voca-vi.git
cd tiny-voca-vi
python3 -m http.server 8787 --directory web
```

Open `http://localhost:8787/` in Chrome, Safari, Edge, or Firefox. The demo automatically fetches the ONNX weights from Hugging Face (or uses local `web/assets/*.onnx` if present) and caches them in browser Cache Storage for offline playback.

---

## Architecture

```text
text ─► Normalizer ─► Northern VI G2P (phoneme_id, tone_id, syl_pos)
     ─► Encoder (4× RoPE Transformer + Depthwise Conv, d=192)
     ─► Phoneme Duration & Pause Predictor ─► Length Regulator
     ─► Frame-Level Prosody Stack (2× blocks) ─► log-F0, voicing, energy
     ─► Acoustic Stack (2× blocks) ─► Vocos-1M ConvNeXt + iSTFT Head ─► 24 kHz PCM
```

- **Training alignment:** Offline CTC forced alignment via Apache-2.0 `facebook/wav2vec2-lv-60-espeak-cv-ft` + `torchaudio.functional.forced_align` + automated bad-pause filtering (drops teacher clips with unexpected mid-phrase `<sp>` stops).
- **F0 extraction:** GPU `torchfcpe` (`50–600 Hz`).
- **Losses:** Multi-resolution STFT + log-mel L1 + pitch + utterance pitch-spread + duration/pause + gradient-norm-matched MPD/MRD GAN.

---

## Known v0.1 Limitations & Roadmap

- **Mild room-echo / hall timbre:** Inherent to unconstrained-phase Vocos iSTFT; we plan to explore phase/harmonic conditioning in v0.2.
- **Open-syllable *nặng* & *huyền* edge cases:** Trained on 4.1 h of Wikipedia prose; scaling to 15–20 h with diverse dialogue/questions and explicit tone minimal-pair coverage is next.
- **Glued foreign loanwords & abbreviations:** Adding a `< 50 KB` JSON override dictionary for terms like *Campuchia*, *Singapore*, `8h30`, `TP.HCM`.

---

## License & Credits

Licensed under **Apache-2.0** (see [LICENSE](LICENSE)).

- Backbone, training recipe, and ONNX export tricks adapted from [`n4ze3m/tiny-voca`](https://github.com/n4ze3m/tiny-voca) (Apache-2.0).
- Training audio distilled from [`pnnbao-ump/VieNeu-TTS-v3-Turbo`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) (Apache-2.0, voice: *Mai Anh*) over Vietnamese Wikipedia prose (`wikimedia/wikipedia` `20231101.vi`, CC BY-SA 4.0).
- Forced alignment performed offline with `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0); evaluation scored with `vinai/PhoWhisper-medium` (BSD-3-Clause).
