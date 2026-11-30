# TinyVoca-Vi (v0.2.1)

Ultra-lightweight (**4.77M parameters**, **12.39 MB Brotli**, **3 Northern Vietnamese female voices in ONE ONNX file**, **24 kHz mono**) Text-to-Speech running **100% client-side in the browser** via single-thread ONNX Runtime Web (WASM SIMD)—no backend, no Python at runtime, works offline after first load.

- **Live Browser Demo (GitHub Pages):** [datmt.github.io/tiny-voca-vi](https://datmt.github.io/tiny-voca-vi/)
- **Live Browser Demo (Hugging Face Space):** [huggingface.co/spaces/datmt24/tiny-voca-vi](https://huggingface.co/spaces/datmt24/tiny-voca-vi)
- **Pretrained weights (Apache-2.0):** [huggingface.co/datmt24/tiny-voca-vi](https://huggingface.co/datmt24/tiny-voca-vi)
- **Design docs:** [prd.md](prd.md) · [architecture.md](architecture.md) · [v0.2_plan.md](v0.2_plan.md)

---

## What's New in v0.2.1

- **Pauses in the right places:** punctuation inside a sentence now gets a minimum pause in the ONNX graph (comma 160 ms, inner full stop 300 ms, scaled by `pause` and `speed`). In v0.2 *Quỳnh Anh* skipped about half of all commas. Brackets, spaced dashes, line breaks, `...`, `v.v.`, initials and number ranges are handled in the text front-end, and the demo adds a gap between sentences.
- **Clear *p* sounds (*Sa Pa*, *Paris*, *pound*):** fine-tuned on 0.8 h of p-rich speech (v0.2's *Quỳnh Anh* data had 6 *p* onsets). A phoneme recognizer hears *p* as *p* on held-out sentences: *Quỳnh Anh* 28% → 85%, *Mai Anh* 41% → 81%, *Trúc Ly* 61% → 87%.
- **Reads abbreviations, currencies, units, English and foreign words:** `4.000 USD/ounce`, `UBND TP.HCM`, `10h30`, *Opasada*, and the look-alike `Ð`.
- **Tones, stated plainly:** on the 48-word test *Quỳnh Anh* scores 79.2% (v0.2: 87.5%), *Trúc Ly* 91.7% (85.4%), *Mai Anh* 75.0% (77.1%). On a wider test (same 48 words, 3 carrier sentences, 2 recognizers) they score 86.6% / 84.0% / 79.5% against 84.2% / 83.0% / 81.9%, so we see no clear change overall.
- **Known limits:** long sentences without punctuation get no breath; *Trúc Ly* has a 7–8% word error rate on the general sentences in both versions.

## What's New in v0.2

- **3 Northern (*miền Bắc*) Female Voices in 1 ONNX File (`+1.5 KB` total overhead):**
  - `voice_id = 1` — **Quỳnh Anh** *(default)*: Storytelling timbre, clearest tones (**`0.16%` CER**, **`87.5%`** minimal-pair tone accuracy — **+8.3 pts** over v0.1).
  - `voice_id = 2` — **Trúc Ly**: Youngest, liveliest & expressive timbre (**`85.4%`** minimal-pair tone accuracy).
  - `voice_id = 0` — **Mai Anh**: Crisp news-anchor timbre (**`77.1%`** minimal-pair tone accuracy).
- **Eliminated the v0.1 "hall / room echo" effect:** Replaced unconstrained-phase Vocos-1M with **voicing-gated pitch-locked `HN-Vocos`** — a band-limited harmonic pulse train locked to predicted `F0` and gated by voicing probability feeds a complex harmonic filter + additive unvoiced residual, removing phase-induced echo while keeping zero static on `r/s/x` fricatives.
- **Studio-clean silence & endings:** Zeroes unmonitored DC (`0 Hz`), sub-25 Hz, and Nyquist (`12 kHz`) bins inside `HNVocosHead` and the ONNX graph (`mean(DC) = 0.000000`, trailing silence peak `0.00001`).
- **Trained on 12.11 h clean native-Vietnamese speech** (~4.0 h per voice, strict native-syllable + `PhoWhisper` CER filtering, 0 alignment failures).

---

## Benchmarks

Evaluated free-running from raw Vietnamese text with `vinai/PhoWhisper-medium` (diacritics kept):

| Release / Variant | Voices | Params | ONNX FP16 (Raw / Brotli) | Native 1T RTF | Minimal-Pair Tone Acc (48 pairs) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`v0.2.1-hnvocos`** *(recommended)* | **3** | **4.77M** | `14.32 MB` / `12.39 MB` | **`0.0125`** (~80× RT) | 79.2% (*Quỳnh Anh*) · 91.7% (*Trúc Ly*) · 75.0% (*Mai Anh*); wider test 86.6 / 84.0 / 79.5% | Minimum pauses, clear *p*, `0.09%` CER (*Quỳnh Anh*) |
| `v0.2-hnvocos` | **3** | **4.77M** | `14.32 MB` / `12.37 MB` | **`0.0125`** (~80× RT) | **87.5%** (*Quỳnh Anh*) · **85.4%** (*Trúc Ly*) · **77.1%** (*Mai Anh*) | Echo-free `HN-Vocos`, `0.16%` general CER (*Quỳnh Anh*), `dur_exact=True`, `has_dft=False` |
| `v0.1-1024` | 1 | 4.66M | `13.84 MB` / `9.99 MB` | `0.0098` (~102× RT) | `79.2%` (*Mai Anh*) | `0.00%` general CER; mild hall echo |
| `v0.1-512` | 1 | 4.55M | `10.46 MB` / `8.74 MB` | `0.0086` (~116× RT) | `70.8%` (*Mai Anh*) | `0.20%` general CER; smallest v0.1 |

---

## Core Highlights

- **Zero-dependency `~12 KB` (gzipped) Vietnamese G2P (`web/g2p.js` & `src/tiny_voca_vi/g2p.py`):** Rule-based Northern (*miền Bắc*) orthographic G2P + normalizer (numbers, decimals, `%`, dates, currencies, units, abbreviations, common English words, generic foreign-word reader) with bit-for-bit Python/JS parity and zero binary dictionary download.
- **Fast on 1 CPU thread:** `RTF = 0.0125` (~80× real time on native 1-thread ARM64), ~3 s cold start on Android over local Wi-Fi, offline caching via Cache Storage.
- **Zero `DFT` ONNX ops:** Harmonic analysis + iSTFT synthesis exported as fixed `conv1d` / `conv_transpose1d` kernels + FP16 weight/kernel storage (`Cast(FP16→FP32)` compute) for full WASM SIMD compatibility.
- **Deterministic controls:** `voice_id` (`0/1/2`), `speed` (`0.7–1.5×`), `pitchShift` (`-4` to `+4` semitones), and `pause` (`0.5–2.0×`) directly inside the ONNX graph.
- **Vietnamese-aware clause chunking:** Splits on real punctuation and syntactic function-word boundaries so 2-syllable compounds (*ủng hộ*, *tổ chức*, *thành công*) are never chopped in half.

---

## Quick Start: Run the Browser Demo

```bash
git clone https://github.com/datmt/tiny-voca-vi.git
cd tiny-voca-vi
python3 -m http.server 8787 --directory web
```

Open `http://localhost:8787/` in Chrome, Safari, Edge, or Firefox. The demo automatically fetches the ONNX weights from Hugging Face (or uses local `web/assets/*.onnx` if present) and caches them in browser Cache Storage for offline playback.

---

## Architecture (v0.2)

```text
text ─► Normalizer ─► Northern VI G2P (phoneme_id, tone_id, syl_pos)
     ─► Encoder (4× RoPE Transformer + Depthwise Conv, d=192) + voice_id emb
     ─► Phoneme Duration & Pause Predictor ─► Length Regulator + voice_id emb
     ─► Frame-Level Prosody Stack (2× blocks) ─► log-F0, voicing_prob, energy
     ─► Acoustic Stack (2× blocks)
     ─► Voicing-Gated Pitch-Locked HN-Vocos (Harmonic Filter + Residual + iSTFT) ─► 24 kHz PCM
```

- **Training alignment:** Offline CTC forced alignment via Apache-2.0 `facebook/wav2vec2-lv-60-espeak-cv-ft` + `torchaudio.functional.forced_align` + automated bad-pause filtering.
- **F0 extraction:** GPU `torchfcpe` (`50–600 Hz`).
- **Losses:** Multi-resolution STFT + log-mel L1 + pitch + utterance pitch-spread + duration/pause + gradient-norm-matched MPD/MRD GAN.

---

## Roadmap

- **v0.2.x / Epic #1:** Add `< 50 KB` loanword/abbreviation override dictionary (*Campuchia*, *Singapore*, `8h30`, `TP.HCM`), scale to 15–20 h with richer dialogue/question prosody, and add Southern (*miền Nam*) / male voices.
- **v0.3 / Epic #2:** Expressive emotion conditioning (`neutral`, `happy`, `sad`, `angry`) once clean Apache-2.0 Northern emotion speech data is available.

---

## License & Credits

Licensed under **Apache-2.0** (see [LICENSE](LICENSE)).

- Backbone, training recipe, and ONNX export tricks adapted from [`n4ze3m/tiny-voca`](https://github.com/n4ze3m/tiny-voca) (Apache-2.0).
- Training audio distilled from [`pnnbao-ump/VieNeu-TTS-v3-Turbo`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) (Apache-2.0, presets *Mai Anh*, *Quỳnh Anh*, *Trúc Ly*) over Vietnamese Wikipedia prose (`wikimedia/wikipedia` `20231101.vi`, CC BY-SA 4.0).
- Forced alignment performed offline with `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0); evaluation & filtering scored with `vinai/PhoWhisper-medium` (BSD-3-Clause).
