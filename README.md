# TinyVoca-Vi (v0.2.4)

Ultra-lightweight (**4.77M parameters**, **12.39 MB Brotli**, **Northern Vietnamese voices in ONE ONNX file (v0.2.3 and v0.2.4: male + female; v0.2.0 to v0.2.2: 3 female)**, **24 kHz mono**) Text-to-Speech running **100% client-side in the browser** via single-thread ONNX Runtime Web (WASM SIMD)—no backend, no Python at runtime, works offline after first load.

- **Live Browser Demo (GitHub Pages):** [datmt.github.io/tiny-voca-vi](https://datmt.github.io/tiny-voca-vi/)
- **Live Browser Demo (Hugging Face Space):** [huggingface.co/spaces/datmt24/tiny-voca-vi](https://huggingface.co/spaces/datmt24/tiny-voca-vi)
- **Pretrained weights (Apache-2.0):** [huggingface.co/datmt24/tiny-voca-vi](https://huggingface.co/datmt24/tiny-voca-vi)
- **Design docs:** [architecture.md](architecture.md) (as built, with [lessons learned](architecture.md#11-lessons-learned)) · [prd.md](prd.md) · [v0.2_plan.md](v0.2_plan.md)

---

## What's New in v0.2.4

- **Fixes the pause inside rare word pairs such as *sư tử*** by fine-tuning v0.2.3 for 8,000 steps on its 10 h plus 3.3 h of new VoxCPM2 speech chosen to add missing word pairs. Word-final vowel length error on *sư tử* sentences: 2.42 to 2.23 frames (male), 2.73 to 2.51 (female); other unseen pairs improve little.
- **Scores** (ONNX, PhoWhisper-medium): CER 0.25% / 0.27% (male / female); 48-pair tone test 70.8% / 89.6%. The male tone score is lower than v0.2.3 (81.3%); v0.2.3 stays available.
- Same architecture, interface and size as v0.2.3.

## What's New in v0.2.3

- **A Northern male voice and a new Northern female voice:** `voice_id = 0` is the male voice and `voice_id = 1` the female voice. This is a new model trained from scratch, not a fine-tune of v0.2.x, and the v0.2.x models (3 female voices) are unchanged and still available.
- **Trained on speech from VoxCPM2:** 10.0 h (4.98 h male, 5.02 h female) generated with [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0), cloned from two reference clips that VoxCPM2 itself generated, so no recording of a real person is involved. Texts are Vietnamese Wikipedia sentences plus number sentences. Clips with missing words, odd length or a different voice were set aside (22 of 4,088 male, 12 of 3,982 female).
- **Same architecture and ONNX interface as v0.2.2:** 4.77M parameters, 12.38 MB Brotli, native single-thread RTF 0.0129. 26,000 steps took 53 minutes on one GB10. The `stress` input and minimum pauses at punctuation work as in v0.2.2.
- **Scores, stated plainly** (the ONNX file, free-running, `vinai/PhoWhisper-medium`): general-sentence CER 0.62% (male) and 0.21% (female); 48-pair tone test 81.3% (male) and 85.4% (female). The female voice scores 33% on *hỏi* pairs; the test has few words per tone, so treat per-tone numbers as a hint.
- **"linh" after "trăm":** VoxCPM2 tends to drop the word in *ba trăm linh năm*, so the training text writes a comma before *linh* to keep the word in the clip. Number sentences were included in the training data.
- **Known limits:** a slight auto-tuned quality, which is already audible in some of the VoxCPM2 recordings the model learned from. Each voice has only 5 h of speech. A higher Pitch Shift hides the effect, most clearly on the female voice. Method and results: [`voxcpm2_recipe.md`](voxcpm2_recipe.md).

**Docs:** [Training on your own voice, step by step](docs/TRAINING_GUIDE.md) · [Architecture layer by layer](docs/ARCHITECTURE_LAYERS.md) · [Engineering record](architecture.md)

## What's New in v0.2.2

- **Foreign words are read as English, with stress and rhythm:** about 39,000 English words and names are respelled from CMUdict (*lake* → "lếch", *update* → "ấp đết"). Other words keep the letter rules; main stress is guessed with the Latin rule (*Palsada* → **pan**-sa-đa).
- **New `stress` input in the ONNX graph:** per-token duration, pitch and energy offsets. No retraining: the weights are those of v0.2.1 and Vietnamese text without foreign words gives identical audio (max difference 0 on 60 sentences, 3 voices). **Breaking for direct ONNX users:** `stress` is required; pass `(1, 0, 0)` for every token to get the v0.2.1 behaviour.
- **Uneven rhythm:** middle syllables of a foreign word are compressed, so syllables no longer arrive on an even beat. On 400 held-out words in a Vietnamese carrier sentence, `whisper-large-v3-turbo` writes the English word for 145–148 with stress against 113–131 without (per voice). On a separate set of 300 words, *Quỳnh Anh*, the new readings alone went from 49 to 82.
- **Known limits:** consonant clusters (*cl-*, *st-*) are still rarely recognised, because the model was trained on Vietnamese only; names outside the dictionary are read by letter rules.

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
| **`v0.2.4-hnvocos`** *(male + female, latest)* | **2** | **4.77M** | `14.33 MB` / `12.38 MB` | **`0.0123`** | 70.8% (*male*) · 89.6% (*female*) | v0.2.3 plus a coverage fine-tune; CER 0.25% / 0.27% |
| **`v0.2.3-hnvocos`** *(male + female)* | **2** | **4.77M** | `14.33 MB` / `12.38 MB` | **`0.0129`** (~78× RT) | 81.3% (*male*) · 85.4% (*female*) | Retrained on VoxCPM2 speech; CER 0.62% / 0.21% |
| **`v0.2.2-hnvocos`** *(3 female voices)* | **3** | **4.77M** | `14.33 MB` / `12.39 MB` | **`0.0123`** (~80× RT) | as v0.2.1 (same weights) | Foreign words with stress, `stress` input |
| `v0.2.1-hnvocos` | **3** | **4.77M** | `14.32 MB` / `12.39 MB` | **`0.0125`** (~80× RT) | 79.2% (*Quỳnh Anh*) · 91.7% (*Trúc Ly*) · 75.0% (*Mai Anh*); wider test 86.6 / 84.0 / 79.5% | Minimum pauses, clear *p*, `0.09%` CER (*Quỳnh Anh*) |
| `v0.2-hnvocos` | **3** | **4.77M** | `14.32 MB` / `12.37 MB` | **`0.0125`** (~80× RT) | **87.5%** (*Quỳnh Anh*) · **85.4%** (*Trúc Ly*) · **77.1%** (*Mai Anh*) | Echo-free `HN-Vocos`, `0.16%` general CER (*Quỳnh Anh*), `dur_exact=True`, `has_dft=False` |
| `v0.1-1024` | 1 | 4.66M | `13.84 MB` / `9.99 MB` | `0.0098` (~102× RT) | `79.2%` (*Mai Anh*) | `0.00%` general CER; mild hall echo |
| `v0.1-512` | 1 | 4.55M | `10.46 MB` / `8.74 MB` | `0.0086` (~116× RT) | `70.8%` (*Mai Anh*) | `0.20%` general CER; smallest v0.1 |

---

## Core Highlights

- **Zero-dependency `~15 KB` (gzipped) Vietnamese G2P (`web/g2p.js` & `src/tiny_voca_vi/g2p.py`):** Rule-based Northern (*miền Bắc*) orthographic G2P + normalizer (numbers, decimals, `%`, dates, currencies, units, abbreviations, generic foreign-word reader) with bit-for-bit Python/JS parity, plus an English word list (`web/en_lexicon.js`, ~250 KB gzipped, derived from CMUdict). Without the word list, unknown words fall back to letter rules.
- **Fast on 1 CPU thread:** `RTF = 0.0125` (~80× real time on native 1-thread ARM64), ~3 s cold start on Android over local Wi-Fi, offline caching via Cache Storage.
- **Zero `DFT` ONNX ops:** Harmonic analysis + iSTFT synthesis exported as fixed `conv1d` / `conv_transpose1d` kernels + FP16 weight/kernel storage (`Cast(FP16→FP32)` compute) for full WASM SIMD compatibility.
- **Deterministic controls:** `voice_id` (`0/1/2`), `speed` (`0.7–1.5×`), `pitchShift` (`-4` to `+4` semitones), and `pause` (`0.5–2.0×`) and per-token `stress` directly inside the ONNX graph.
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
- English readings derived from [CMUdict](https://github.com/cmusphinx/cmudict) (BSD-style, see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)); the word selection uses Vietnamese Wikipedia document counts.
- Forced alignment performed offline with `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0); evaluation & filtering scored with `vinai/PhoWhisper-medium` (BSD-3-Clause).
- Training audio for v0.2.3 generated with [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0; no code or weights redistributed) over Vietnamese Wikipedia sentences. Clips were checked with `vinai/PhoWhisper-medium` and `microsoft/wavlm-base-plus-sv` (used only to flag clips; nothing from them is in the model).
