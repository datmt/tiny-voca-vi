# Architecture: TinyVoca-Vi

How the system works as built (**v0.2.2**; v0.2.3 and v0.2.4 keep the architecture and interface, see §11.1), why each choice was made, and what we learned. Companion to [`prd.md`](prd.md).

The first version of this document was a plan. Several of its choices did not survive contact with data (source-filter vocoder, learned alignment, no GAN, single voice). §11 records what replaced them and why. The original plan is in git history (`git show v0.1.0:architecture.md`).

**Contents:** 1 Principles · 2 Pipeline · 3 Text front-end · 4 Model · 5 Training · 6 ONNX interface · 7 Browser runtime · 8 Evaluation · 9 Status against targets · 10 Deferred · 11 Lessons learned

---

## 1. Design Principles

1. **Test the riskiest assumption first, in isolation.** Vocoder physics were tested with oracle features before any text-to-speech training.
2. **Adapt working foundations.** Backbone, losses and export tricks come from [`n4ze3m/tiny-voca`](https://github.com/n4ze3m/tiny-voca) (Apache-2.0).
3. **Short edit → listen loop.** Every experiment ends in a side-by-side listening page. Ears make the final decision (§11.6).
4. **Add complexity only when a measurement demands it.**
5. **One deterministic front-end.** Python (training) and JS/TS (browser) must produce identical tokens; tests enforce it.
6. **Keep the public track clean.** Public weights use only Apache-2.0 / BSD / CC BY-SA sources.

---

## 2. End-to-End Pipeline

```
 text ─► Normalizer ─► Foreign-word reader ─► Northern VI G2P ─► tokens ─► ONNX model ─► 24 kHz PCM
         numbers,      lexicon, CMUdict       phoneme_id         + stress   encoder
         dates, units, table, letter rules,   tone_id            per token  durations, pitch, energy
         currency,     stress marks           syl_pos                       HN-Vocos
         pauses
 └────────────────────────── Web Worker, single WASM thread ──────────────────────────┘ ─► AudioWorklet
```

---

## 3. Text Front-End

`src/tiny_voca_vi/g2p.py` + `lexicon.py` + `en_lexicon.txt`, mirrored in `web/g2p.js`, `web/g2p.ts` and `web/en_lexicon.js`.

### 3.1 Normalization
Numbers, decimals, percentages, dates, times, currencies, units, abbreviations, acronyms and number ranges become spoken Northern Vietnamese (*nghìn*, not *ngàn*). Layout becomes punctuation the model can pause on: line breaks, bullets, brackets, spaced dashes, `...`. Look-alike characters (`Ð`) and invisible characters are folded. Normalization is idempotent.

### 3.2 G2P
Rule-based: Vietnamese spelling decomposes deterministically into onset, medial, nucleus, coda and tone. `sea-g2p` was rejected because it has no WASM build and needs a ~50 MB binary dictionary. The JS is about 15 KB gzipped.

### 3.3 Foreign words
Lookup order:

1. Curated readings (`ENGLISH`, `ABBREV`): brands, loanwords, places.
2. `en_lexicon.txt`: 38,922 English words respelled in Vietnamese syllables from CMUdict by `scripts/build_en_lexicon.py`. The word list is CMUdict ∩ words found in at least 3 long Vietnamese Wikipedia articles.
3. Accent folding (*rivière*) and compounds of two known words.
4. `respell_foreign`: letter rules for everything else.

The conversion from ARPAbet to Vietnamese happens at **build time**, so the browser only looks words up and there is no second implementation to keep in step. Schwas take the colour of the letter that spells them (*Maria* → "ma ri a", not "mơ ri ơ").

**Stress.** A foreign word is tied with `‿` and marked: `↑` main stress, `→` secondary, `↓` inserted vowel ("cờ" in *clip*), nothing = unstressed. Known words use CMUdict stress. Others use the Latin rule: the second-last syllable if heavy, otherwise the one before it (*Palsada* → `↑pan‿sa‿đa`). Old loanwords (*taxi*, *vitamin*) and Vietnamese words stay even.

### 3.4 Tokens

| Stream | Values |
|---|---|
| `phoneme_id` | 47 symbols: specials, punctuation, Northern phonemes |
| `tone_id` | 0 none, 1–6 *ngang, huyền, sắc, hỏi, ngã, nặng*, copied to every phoneme of the syllable |
| `syl_pos` | 0 onset, 1 medial/nucleus, 2 coda, 3 non-syllabic |
| `stress` | level per token, expanded to (duration factor, semitones, energy); neutral is (1, 0, 0) |

### 3.5 Chunking
Split on sentences, then on clause punctuation, then on Vietnamese function words; two-syllable compounds are never cut. First chunk up to 14 words (when a split point exists), later ones up to 38. A tied foreign word counts as one word and is never split.

---

## 4. Acoustic Model

`src/tiny_voca_vi/model.py`, **4,768,073 parameters**, non-autoregressive, 3 voices in one graph.

### 4.1 Blocks

| Part | Config | Params |
|---|---|---:|
| Phoneme, tone, `syl_pos`, voice embeddings | d = 192 | 0.01M |
| Encoder | 4 × RoPE Transformer + depthwise conv | 1.59M |
| Duration / pause predictor | 2 × conv | 0.12M |
| Prosody stack + heads (log-F0, voicing, energy) | 2 blocks, **per frame** | 0.80M |
| Acoustic stack | 2 blocks | 0.79M |
| HN-Vocos | ConvNeXt, dim 192, 4 layers, 1024-pt STFT, hop 256 | 1.45M |

### 4.2 Frame-level pitch
One Vietnamese rhyme carries a rising, falling, dipping or broken contour, so pitch is predicted per frame after length regulation, not per phoneme.

### 4.3 Explicit prosody is the control surface
Duration, pitch, voicing and energy are separate, readable values inside the graph. `speed`, `pitch_shift`, `pause`, minimum pauses and `stress` all act on them, so the pause and stress features needed **no retraining**. This was the most useful property of the design.

### 4.4 Waveform head: HN-Vocos
1. A band-limited pulse train is generated from F0 (24-bit phase accumulator, float32-safe) and gated by voicing probability.
2. Its STFT is multiplied by a predicted complex filter. This locks voiced phase to the pitch oscillator, so there is no hall echo.
3. A predicted residual is added for fricatives and breath, so there is no static.
4. `spec_mask` zeroes bins 0, 1 and Nyquist, which no loss covers.
5. Inverse STFT by fixed `conv_transpose1d` kernels. No `DFT` ops.

### 4.5 Runtime controls

| Control | Mechanism |
|---|---|
| `speed` | Divides durations; cumulative rounding; spoken tokens keep ≥ 1 frame |
| `pitch_shift` | Adds semitones to log-F0 |
| `pause` | Scales silence and punctuation only |
| Minimum pauses | Comma 15 frames (160 ms), inner full stop 28 (300 ms); not on the final mark |
| `stress` | Per token: duration factor, semitones, energy. Pitch and energy are smoothed over 7 frames (75 ms) |

---

## 5. Training

### 5.1 Data
Audio distilled from `VieNeu-TTS-v3-Turbo` presets (Apache-2.0, watermark off) over Vietnamese Wikipedia sentences (CC BY-SA): 12.11 h, about 4 h per voice. Clips pass strict native-syllable and `PhoWhisper` CER filters. v0.2.1 adds 0.8 h of *p*-rich speech.

### 5.2 Alignment
Offline CTC forced alignment with `wav2vec2-lv-60-espeak-cv-ft` (annotation only, never exported). Clips with a long pause in an unpunctuated place are dropped.

### 5.3 Pitch
GPU `torchfcpe`, 50–600 Hz.

### 5.4 Losses and schedule
Multi-resolution STFT + log-mel + F0 + pitch spread + duration + pause + voicing + energy. 26,000 steps, lr 4e-4 cosine. A GAN (5 × MPD, 1 × MRD, gradient-norm matched) joins at step 12,000. v0.2.1 is an 8,000-step fine-tune.

### 5.5 Export
Opset 17, FP16 storage with FP32 compute; the fixed STFT kernels are also stored in FP16. The duration head, STFT envelopes, ramp and `spec_mask` stay FP32. Checks on each export: identical durations against PyTorch, bit-exact repeat runs, no `DFT` ops.

---

## 6. ONNX Interface (v0.2.2)

| Input | Type | Shape |
|---|---|---|
| `phoneme_ids`, `tone_ids`, `syl_pos` | int64 | [1, T] |
| `voice_id` (0 Mai Anh, 1 Quỳnh Anh, 2 Trúc Ly) | int64 | [1] |
| `speed`, `pitch_shift`, `pause` | float32 | [1] |
| `stress` (required from v0.2.2) | float32 | [1, T, 3] |

Outputs: `audio` float32 [1, N × 256], `durations` int64 [1, T].

---

## 7. Browser Runtime

### 7.1 Threads
Worker: front-end and inference on one WASM thread with SIMD (no COOP/COEP headers needed). Main thread: `AudioWorklet` queue, falling back to buffer sources where worklets are unavailable (plain-HTTP LAN).

### 7.2 Size

| Item | Size |
|---|---|
| Model | 14.33 MB raw, 12.39 MB Brotli |
| `g2p.js` | ~15 KB gzipped |
| `en_lexicon.js` | ~250 KB gzipped; optional, unknown words then use letter rules |

### 7.3 Latency
A short first chunk keeps time-to-first-audio independent of text length. Native single-thread RTF is 0.0123; headless Chromium on the same machine shows about 0.023–0.028. Session creation includes a warm-up run.

### 7.4 Caching
Weights live in Cache Storage, keyed by URL. Script URLs carry `?v=<release>` so a returning visitor never mixes an old `g2p.js` with a new worker. Bump it each release, and upload the model before the demo.

---

## 8. Evaluation

| Check | Method |
|---|---|
| General CER | `PhoWhisper-medium`, free-running from text, diacritics kept |
| Tones | 48 minimal pairs in carrier sentences; wider version with 3 carriers and 2 recognizers |
| *p* sounds | Phoneme recognizer on held-out sentences |
| Foreign words | Does `whisper-large-v3-turbo` write the English word in a Vietnamese carrier sentence? |
| Rhythm | nPVI over vowel-to-vowel intervals inside foreign words (0 = perfectly even beat) |
| Front-end | `tests/test_g2p_lexicon.py`: expected readings, fuzzing, idempotence, Python/JS/TS parity (62,435 texts for v0.2.2) |
| Regression | Vietnamese without foreign words must give identical audio when weights are unchanged (max difference 0 on 60 sentences) |
| Demo | Headless Chromium: load, speak, change controls, switch model, no console errors |
| Final | Human listening on side-by-side pages |

---

## 9. Status Against the PRD

| Target | Result |
|---|---|
| RTF ≤ 0.15 laptop, ≤ 0.20 phone (WASM) | About 0.023–0.028 in headless Chromium on the development machine. **No recorded measurement on an iPhone or a mid-range Android** |
| Model ≤ 7 MB compressed, total ≤ 15 MB | **Missed.** The model alone is 12.39 MB; with the runtime the total is probably slightly above 15 MB (not itemized) |
| Tone accuracy ≥ 95% | **Missed.** 79.2 / 91.7 / 75.0% (Quỳnh Anh / Trúc Ly / Mai Anh). The teacher scored 89.6% on its own audio (Mai Anh), so 95% was above the measured ceiling |
| CER within 2 points of reference | Mai Anh 0.2% against a teacher at 0.07%; Quỳnh Anh 0.09%. Trúc Ly 7–8%, cause unknown |
| Blind A/B against Piper, MOS ≥ 3.8 | **No results recorded** |

---

## 10. Deferred

| Item | Path |
|---|---|
| Consonant clusters (*cl-*, *st-*) | Fine-tune on foreign-word speech, after the teacher passes a listening test |
| Breath in long unpunctuated sentences | Phrase-break prediction or data |
| Emotion | Needs clean, licensed Northern emotional speech |
| Southern / Central dialects, male voices | Dialect rewrite rules plus matching data |
| WebGPU, multi-threaded WASM | Progressive enhancement only |
| Sub-sentence streaming | Only if time-to-first-audio becomes a problem |

---

## 11. Lessons Learned

### 11.1 Timeline

| Release | Challenge | What fixed it |
|---|---|---|
| v0.1 | Static from tiny DSP vocoders; alignment collapse | Vocos head, offline CTC alignment |
| v0.2 | "Large hall" echo; one voice only | HN-Vocos (phase locked to pitch); voice embeddings (+1.5 KB) |
| v0.2.1 | Skipped commas; *p* not heard as *p* | Minimum pauses in the graph; *p*-rich fine-tune |
| v0.2.2 | Foreign words spelled out, flat and evenly spaced | CMUdict readings; `stress` input; uneven timing |
| v0.2.3 | One voice; no male | New 2-voice model trained on VoxCPM2 speech; see `voxcpm2_recipe.md`. Slight auto-tune inherited from the teacher; a higher Pitch Shift helps, most on the female voice |
| v0.2.4 | Pause inside *sư tử*; some word pairs missing from the text | 8,000-step fine-tune of v0.2.3 on 3.3 h of added coverage speech (`voxcpm2_recipe.md`). Fixes the pause; the male tone score on the 48-pair test fell from 81.3% to 70.8% (female rose from 85.4% to 89.6%), unconfirmed by ear |

### 11.2 Vocoder

| Tried | Result |
|---|---|
| 25.8k source-filter | Static on voiced words (spectral loss only); with a GAN, still static on *r/s* |
| 125k direct-bin source-filter | Best STFT loss of the oracle test (0.859), still less natural than Vocos |
| Vocos 1024 | Clean, but a mild hall echo: phase is predicted freely per frame |
| Vocos 512 | Smaller (8.74 MB), but tones drop from 79.2% to 70.8% |
| iSTFTNet-mini | Smallest, fastest, **lower** mel loss (0.399 against 0.417), and unusable by ear |
| **HN-Vocos** | No echo, no static. Shipped |

- **Loss did not predict quality.** Twice a candidate with a better loss sounded worse (125k source-filter on STFT; iSTFTNet-mini on STFT and mel).
- **Find the cause before adding capacity.** The echo was a phase problem; locking phase to the pitch oscillator solved it.
- **Whatever no loss covers will drift.** End-of-clip pops came from DC and Nyquist bins the spectral loss ignores. Masking them was a one-line cure.
- **GAN cost is in the discriminator.** 3 × MRD cost 210 ms a step against 25 ms for MPD. 5 × MPD + 1 × MRD was enough.

### 11.3 Data and alignment

| Tried | Result |
|---|---|
| Learned MAS alignment | Not adopted: upstream code showed it collapsing onto BOS and spaces at this size. Offline CTC had 0 failures |
| `pyworld`, `pyin` pitch | Slow, and they lose creaky *ngã/nặng*. `torchfcpe` tracks 96–100% of voiced frames |
| Wikipedia shards 1–2 | 87–98.5% bot-written species stubs. Use shard 0 with filters |
| Non-commercial or unlicensed corpora | Excluded from public weights |

- **Check what the data contains.** Quỳnh Anh's 4 h had 6 *p* onsets. Adding 0.8 h of targeted speech moved recognition of *p* from 28% to 85%, and the other voices improved too (41 → 81%, 61 → 87%) without data of their own.
- **The student copies the teacher's faults.** The teacher skips about 53% of commas, so the student did too. A minimum pause in the graph fixed it without new data.
- **Measure the teacher first.** It sets the ceiling; the 95% tone target ignored that.
- **Fine-tuning has side effects.** Quỳnh Anh's 48-word tone score fell from 87.5% to 79.2% while a wider test showed no clear change. Small tests are noisy: report both.

### 11.4 Export and browser

- `DFT` ops, large FP32 `Constant` nodes and plain float32 phase accumulation all needed replacing. Converting initializers alone to FP16 misses the STFT kernels.
- JavaScript `\b` is not Unicode-aware: it split `đ` from `điểm` and read "1.250 điểm" as money. Use explicit lookaheads in both languages.
- Two implementations stay equal only under test. Generate tables from one source, and move logic to build time when possible.
- Stale caches are a release risk, not a detail (§7.4).
- A workflow that fails on every push stops being noticed. The GitHub Pages deploy failed on every push, from the first one, because Pages is not enabled in the repository settings.

### 11.5 Foreign words, stress and rhythm (v0.2.2)

**Readings.** Letter rules read *Lake* as "lac". Three options were considered: more rules, a per-word language guess, a pronunciation dictionary. The dictionary won: CMUdict covers 61% of foreign tokens in Vietnamese Wikipedia, and 250 KB is small beside the model. With the new readings alone, Whisper recognised 82 of 300 test words instead of 49.

**Flat stress.** Better readings still sounded robotic. Measurement showed why: in *Palsada* the unstressed "sa" (277 ms) was longer than "pan" (213 ms). Ablation, 400 words recognised:

| Change | Recognised |
|---|---:|
| None | 121 |
| Longer stressed syllable (× 1.3) | **90** |
| Higher pitch on it (+1.5 st) | 123 |
| More energy on it | 120 |
| Shorter unstressed syllables (× 0.78) | 123 |
| Shorter inserted vowels | 128 |

The textbook cue, lengthening the stressed syllable, was the only harmful one.

**Even beat.** Listening then showed that stress without timing is not enough: syllables still arrived about 200 ms apart. Compressing the **middle** syllables (vowel × 0.45) and inserted vowels (× 0.35) while the last one returns to normal length fixed it. Tuned on one set of words, confirmed on 400 others:

| Held-out, range over 3 voices | nPVI | Recognised of 400 |
|---|---:|---:|
| No stress | 13–19 | 113–131 |
| Pitch and energy with mild shortening | 22–24 | 127–132 |
| **Shipped timing** | **40–48** | **145–148** |

**Other findings**
- Strong settings sound worse to people and machines alike: × 1.5 was too much by ear, and in the first version it halved recognition (82 to 41 of 300 words).
- Weak *-er* endings are better level ("ơ", 46 of 120) than falling ("ờ", 28).
- Conventional Vietnamese spellings are not always the best target. We A/B tested a dozen spelling choices, and some intuitions lost (*-tion* "sần" 47 against "sân" 34).
- Three-letter compound parts split foreign names wrongly (*amidala*, *programa*), so only a short whitelist is allowed.

**Not solved.** Initial clusters: 2 of 120 words recognised for *cl-/br-*, 4 of 120 for *st-*. Two-syllable words have no middle to compress. These are limits of a model that only ever heard Vietnamese syllables.

### 11.6 How to measure

- **Ears decide; metrics explain.** The user's complaints (echo, flat stress, even spacing) were each right before any metric showed them. The job of measurement was to find the cause and stop us fooling ourselves.
- **ASR scores are lower bounds and have priors.** Whisper often writes a correct reading as Vietnamese syllables. Use it to compare variants, not as an absolute score.
- **Tune and report on different words,** and repeat on every voice.
- **Change one thing at a time.** The first stress preset bundled several changes; only an ablation showed that one was harmful.
- **Guard what already works.** Identical audio on ordinary text made the stress change safe to ship.
- **Differences people cannot hear are not worth tuning.** Three final timing variants scored differently but sounded the same, so we stopped.

### 11.7 Process that worked

1. Reproduce the complaint with numbers.
2. Find the cheapest layer that can fix it: text rules, then graph controls, then fine-tuning, then architecture.
3. Build a listening page with the old version beside the new.
4. Confirm on held-out data, all voices, and parity tests.
5. Test the real demo in a browser, then publish model → demo → code.
