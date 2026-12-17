# TinyVoca-Vi: the layers, one by one

A guide for people who want to understand the system well enough to change it. It follows one sentence from text to sound, and for each layer says what goes in, what comes out, where the code is, and what to touch when something sounds wrong.

[`../architecture.md`](../architecture.md) is the engineering record (what was tried, what failed, measurements). This guide is the map. Numbers are for v0.2.3 (4,768,073 parameters, 24 kHz).

Contents: 1 The whole picture · 2 Layer by layer · 3 Training versus inference · 4 The control surface · 5 Where to change what · 6 Files

---

## 1. The whole picture

```
text
 │  L1  Normalizer      numbers, dates, units, layout  -> spoken Northern Vietnamese
 │  L2  G2P + tokens    syllables -> phoneme_id, tone_id, syl_pos, stress
 ▼
tokens  (T ≤ 256)
 │  L3  Encoder         embeddings + 4 Transformer blocks            -> one vector per token
 │  L4  Duration        2 conv layers -> frames per token            -> expand to frames (F ≤ 1600)
 │  L5  Prosody         per frame: log-F0, voicing, energy
 │  L6  Acoustic stack  2 blocks, conditioned on the prosody         -> one vector per frame
 │  L7  HN-Vocos        pulse train at F0 + learned filter + residual -> inverse STFT
 ▼
24 kHz audio  (256 samples per frame = 10.67 ms)
```

Three facts explain most design decisions:

1. **The model is not autoregressive.** It predicts every token's duration first, repeats each token's vector for that many frames, then predicts everything per frame in parallel. That is why it is small and fast (about 78× real time on one CPU thread).
2. **Duration, pitch, voicing and energy are explicit values** in the middle of the graph, not hidden states. Speed, pitch shift, pauses and stress are applied to those values at run time, so many features needed no retraining (§4).
3. **The waveform head is a vocoder tied to the pitch.** It builds a periodic pulse train from the predicted F0, so voiced sound is locked to the pitch by construction.

---

## 2. Layer by layer

### L1. Normalizer
- **In:** raw text. **Out:** text made only of Vietnamese syllables, foreign-word marks and punctuation.
- **What it does:** numbers, decimals, percentages, dates, times, currency, units, abbreviations and ranges become spoken words (*nghìn*, not *ngàn*). Line breaks, bullets, brackets and spaced dashes become punctuation the model can pause on. Look-alike and invisible characters are folded. It is idempotent.
- **Code:** `src/tiny_voca_vi/g2p.py` (`normalize_text`), mirrored in `web/g2p.js` and `web/g2p.ts`.
- **Touch it when:** the model reads something wrongly but would say it correctly if the text were written out.

### L2. G2P and tokens
- **In:** normalised text. **Out:** four parallel streams of length T:

| Stream | Meaning |
|---|---|
| `phoneme_id` | one of 47 symbols: specials, punctuation, Northern phonemes. `<sp>` marks a word gap |
| `tone_id` | 0 none, 1 to 6 = *ngang, huyền, sắc, hỏi, ngã, nặng*; copied to every phoneme of the syllable |
| `syl_pos` | 0 onset, 1 medial or nucleus, 2 coda, 3 non-syllabic |
| `stress` | per token: duration factor, semitone offset, energy offset (neutral is 1, 0, 0) |

- **How:** Vietnamese spelling splits deterministically into onset, medial, nucleus, coda and tone, so G2P is rules, not a model. Foreign words come from a respelled CMUdict list (`en_lexicon.txt`, built at build time by `scripts/build_en_lexicon.py`), then letter rules. Foreign syllables are tied with `‿` and carry stress marks.
- **Code:** `g2p.py`, `lexicon.py`, `en_lexicon.txt`; the browser copies are `web/g2p.js`, `web/en_lexicon.js`.
- **Rule:** Python (training) and JavaScript (browser) must give identical tokens. `tests/test_g2p_lexicon.py` enforces it.

### L3. Encoder
- **In:** the token streams plus `voice_id`. **Out:** a 192-dimensional vector per token.
- **What it is:** embeddings for phoneme, tone, syllable position and voice (together only 0.01M parameters), then 4 Transformer blocks with rotary position encoding and a depthwise convolution (1.59M).
- **Code:** `TinyVocaVi.encode` in `src/tiny_voca_vi/model.py`; blocks in `blocks.py`.
- **Why the voice goes in here:** a new voice costs about 0.4 KB (one embedding), which is why several voices share one file.
- **Touch it when:** tones are confused or context matters (more layers or width; see `ViModelConfig.encoder_layers`, `channels`).

### L4. Duration and length regulation
- **In:** the encoder vectors. **Out:** an integer number of frames per token, then the expanded sequence of F frames.
- **What it is:** two convolution layers (0.12M) predict `log(1 + frames)` per token plus a pause flag. `expand` repeats each token's vector for its frames and adds each frame's position inside its token.
- **Code:** `predict_durations`, `expand` in `model.py`. In the exported graph the same logic sits in `TinyVocaViExportable.forward`, with cumulative rounding so the total length is exact and every spoken token keeps at least 1 frame.
- **Touch it when:** rhythm or pauses are wrong. Both measured problems we found (pauses inside unseen word pairs) were here; see `voxcpm2_recipe.md`.

### L5. Prosody
- **In:** the expanded frames. **Out:** per frame: log-F0 (relative to 200 Hz, clamped 50 to 600 Hz), a voicing logit, and log energy.
- **Why per frame:** a Vietnamese tone is a contour (rising, falling, dipping, broken) inside one rhyme. A per-phoneme pitch value cannot hold it.
- **Code:** `predict_prosody` (2 blocks, 0.80M) and `hard_prosody` in `model.py`. `hard_prosody` turns the voicing logit into 0 or 1; it is the form fed to the next layer. The vocoder gets the soft voicing probability.
- **Touch it when:** pitch sounds wrong or flat. The runtime `pitch_shift` adds semitones to log-F0 here.

### L6. Acoustic stack
- **In:** the prosody hidden states and the (hard) prosody values. **Out:** one vector per frame for the vocoder.
- **What it is:** 2 blocks (0.79M). `decode` in `model.py`.

### L7. HN-Vocos (the waveform head)
- **In:** acoustic vectors, F0, voicing probability. **Out:** audio.
- **Steps** (`HNVocosHead` in `model.py`, helpers in `blocks.py`):
  1. A band-limited **pulse train** is generated at the predicted F0 using a phase accumulator, and gated by the voicing probability.
  2. Its STFT (1024 points, hop 256) is multiplied by a **predicted complex filter**. Because the source carries the pitch phase, voiced sound cannot drift out of phase (this removed the "large hall" echo of v0.1).
  3. A **predicted residual** is added for fricatives and breath, so *s, x, r* are not static.
  4. `spec_mask` zeroes DC, bin 1 and Nyquist, which no loss covers.
  5. An **inverse STFT** built from fixed `conv_transpose1d` kernels, with no `DFT` op in the graph.
- **Known weak point:** a voicing probability between about 0.3 and 0.7 half-opens the gate. At such frames the sound can break or buzz (see the voicing notes in `voxcpm2_recipe.md` and `analysis/PROPOSAL.md`).

---

## 3. Training versus inference

| | Training | Inference |
|---|---|---|
| Durations | taken from forced alignment | predicted (L4) |
| Conditioning for L6 | real pitch, voicing and energy early, then the model's own prediction (a teacher-forcing schedule: hold, then ramp) | the model's own prediction |
| Vocoder input | real F0 and voicing | predicted F0 and voicing |
| Losses | multi-resolution STFT, log-mel, F0, pitch spread, duration, pause, voicing, energy; a GAN (5 period discriminators and 1 resolution discriminator) joins at step 12,000 | none |

The alignment is made offline with a CTC phoneme recognizer (`facebook/wav2vec2-lv-60-espeak-cv-ft`, annotation only, never exported). Pitch comes from `torchfcpe`.

What this means in practice: **the model can only be as clean as its pitch and alignment targets**, and a mismatch between "real pitch in training" and "predicted pitch at run time" is a standing risk (see A3 in `analysis/PROPOSAL.md`).

---

## 4. The control surface (what needs no retraining)

All of these act on the explicit values inside the exported graph (`TinyVocaViExportable.forward`):

| Input | Acts on | Effect |
|---|---|---|
| `voice_id` | encoder embedding | which voice |
| `speed` | durations | divides frames, with cumulative rounding |
| `pitch_shift` | log-F0 | semitones added (also moves the acoustic conditioning) |
| `pause` | silence and punctuation tokens only | scales pause length |
| minimum pauses | punctuation tokens | comma 160 ms, inner full stop 300 ms |
| `stress` `[1, T, 3]` | per token | duration factor, semitones and energy, smoothed over 7 frames |

The ONNX interface: inputs `phoneme_ids`, `tone_ids`, `syl_pos` (int64 `[1, T]`), `voice_id` (int64 `[1]`), `speed`, `pitch_shift`, `pause` (float32 `[1]`), `stress` (float32 `[1, T, 3]`). Outputs: `audio` (float32 `[1, N*256]`) and `durations` (int64 `[1, T]`).

---

## 5. Where to change what

Always try the cheapest layer first (the order that worked in this project):

1. **Text rules** (L1, L2): wrong reading, number or abbreviation, foreign word.
2. **Graph controls** (§4): pauses, stress, speed, pitch. No retraining.
3. **Data and fine-tuning**: a rare word or word pair, a missing sound. Add targeted clips and fine-tune.
4. **Architecture** (L3 to L7): only when a measurement shows capacity or structure is the limit.

| Symptom | Likely layer | First thing to check |
|---|---|---|
| Number or date read wrongly | L1 | `normalize_text` |
| Foreign word spelled out | L2 | `lexicon.py`, `en_lexicon.txt` |
| Commas skipped | L4 / teacher | minimum pauses; did the training audio pause there? |
| Pause or drawl inside a word pair | L4 | durations of the two vowels; was the pair seen in training? |
| Wrong tone | L3 / L5 | tone accuracy by tone; per-frame pitch |
| Echo or reverb | L7 | phase handling in the vocoder |
| Static on *s, r, x* | L7 | residual path |
| Buzz or metallic "auto-tune" | L5 / L7 | pitch contour, voicing gate, **and the training audio itself** |
| Pops at the end of a clip | L7 | DC and Nyquist bins (`spec_mask`) |

A useful test before changing the model: the **oracle** (`scripts/voxcpm_oracle.py`) trains the vocoder with real durations and real pitch. If the oracle already sounds wrong, the training audio is the limit; if it sounds right, the problem is in the predictors.

---

## 6. Files

| Path | What |
|---|---|
| `src/tiny_voca_vi/g2p.py`, `lexicon.py`, `en_lexicon.txt` | L1, L2 |
| `src/tiny_voca_vi/model.py` | L3 to L7, the training model and the ONNX wrapper (`TinyVocaViExportable`) |
| `src/tiny_voca_vi/blocks.py` | Transformer, ConvNeXt, pulse-train helpers |
| `src/tiny_voca_vi/align.py` | CTC aligner and pause detection |
| `scripts/v02_prepare_voice.py` | align, extract features, split train and validation |
| `scripts/voxcpm_train_2voice.py` | training, evaluation, ONNX export |
| `scripts/voxcpm_release.py` | export with minimum pauses and score the ONNX file |
| `scripts/voxcpm_oracle.py` | vocoder oracle test |
| `web/` | demo: worker, JS front-end, page |
| `tests/test_g2p_lexicon.py` | front-end tests and Python/JS/TS parity |
| `architecture.md` | what was tried, measurements and lessons |
| `voxcpm2_recipe.md` | the v0.2.3 data recipe and the quality investigation |
