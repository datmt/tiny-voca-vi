# Architecture: TinyVoca-Vi

Companion to [`prd.md`](prd.md). This document explains **how** the system works and **why** each choice was made, with a bias toward choices that let us validate (or kill) the project quickly and cheaply on local compute (**DGX Spark GB10**, `aarch64`, 128 GB unified memory).

**V1 scope:** one Northern (*miền Bắc*) female voice, WASM-only browser runtime, sentence/clause-level synthesis. Everything else is explicitly deferred (see §10).

---

## 1. Design Principles

1. **Test and isolate the riskiest assumptions first.** The assumptions that can kill the project are: (a) the ~25k DSP source-filter head can physically render glottalized *ngã*/*nặng* tones without buzz, (b) a ~3–5M acoustic model can predict Vietnamese tone contours cleanly, and (c) the ONNX graph runs fast enough on a single WASM thread in Safari/iOS. We isolate **(a)** via a 2-hour **oracle copy-synthesis** test on Day 1 before ever training an end-to-end TTS model.
2. **Adapt working foundations; don't rebuild from scratch.** Fork/adapt `n4ze3m/tiny-voca` (Apache-2.0) directly for the DSP head and ONNX export path.
3. **Shortest possible edit → listen loop.** Learned alignment (MAS) instead of MFA removes an external alignment pipeline; local GB10 GPU makes each experiment a few hours instead of days.
4. **Add complexity only when a metric demands it.** No GAN loss, no multi-speaker pretraining, no WebGPU, no custom ORT build, no INT8 until a measured gap justifies them.
5. **One deterministic front-end spec.** A tiny (~250-line) rule-based Northern Vietnamese G2P runs natively in TypeScript (browser) and Python (training), verified bit-for-bit on 100k syllables. Any train/inference mismatch is a CI failure.
6. **Everything measurable is automated.** Each checkpoint is scored by one script; humans listen only at decision gates and on a fixed listening page.

---

## 2. End-to-End Pipeline

```
 ┌──────────────────────────── Browser (Web Worker) ─────────────────────────────┐
 │                                                                               │
 │  text ──► Normalizer ──► VI G2P ────► Tokenizer ──► Chunker ──► ONNX model ──►│──► Float32 PCM
 │          (numbers,       (rule-based  (phoneme_id,  (clause     (encoder +    │    24 kHz mono
 │           dates, %,       + JSON       tone_id,      split,      variance +   │        │
 │           currency)       overrides)   syl_pos)      ≤ N tok)    decoder +    │        ▼
 │                                                                  DSP synth)   │   AudioWorklet
 │                                                                               │   playback queue
 └───────────────────────────────────────────────────────────────────────────────┘   (main thread)
```

Training uses the mirrored Python implementation of the exact same normalizer + rule-based G2P spec, cross-checked against the TypeScript implementation on the full Vietnamese syllable inventory and evaluation sets.

---

## 3. Text Front-End

### 3.1 Normalization
Rule-based expansion to spoken Northern Vietnamese words:

| Input | Output |
|---|---|
| `4,5%` | *bốn phẩy năm phần trăm* |
| `1.250` | *một nghìn hai trăm năm mươi* (Northern: *nghìn*, not *ngàn*) |
| `29/11/2026` | *ngày hai mươi chín tháng mười một năm hai nghìn không trăm hai mươi sáu* |
| `50.000đ` | *năm mươi nghìn đồng* |

V1 handles numbers, decimals, percentages, dates, times, currency, and common abbreviations. Unknown Latin-script words fall back to a Vietnamized letter-by-letter or loanword reading (true English code-switching is deferred).

### 3.2 G2P: Rule-Based Northern Vietnamese (Why Not `sea-g2p`)
V1 uses a **rule-based Northern Vietnamese G2P** (~250 lines of logic, < 10 KB) plus a small JSON override table (< 50 KB) for loanwords and exceptions.

**Why this instead of `pnnbao97/sea-g2p`:**
- Vietnamese *Chữ Quốc Ngữ* is ~99% phonemically regular: every native syllable decomposes deterministically via Unicode NFD/NFC into `(onset, medial, nucleus, coda, tone_id)` using ~25 onsets × ~150 rhymes × 6 tones.
- `sea-g2p` has **no official WASM/TS build** (it is Rust + Python + C ABI using `mmap`), and its full multilingual `sea_g2p.bin` is **~50 MB**—blowing the entire 15 MB browser budget unless stripped and compiled to `wasm32` with an `mmap` shim.
- `sea-g2p` outputs flat IPA strings with inline stress/tone markers (requiring fragile reverse-parsing to recover `syl_pos` and `tone_id`) and bundles its own normalizer.
- A tiny shared rule-based G2P eliminates ~3–50 MB of download, removes a Rust→WASM porting project, and yields exact `syl_pos` and `tone_id` directly.

### 3.3 Token Format
Because the rule-based G2P parses orthographic syllables directly into structural slots, every phoneme natively gets three parallel IDs with zero IPA re-parsing:

| Stream | Values | Purpose |
|---|---|---|
| `phoneme_id` | Northern VI IPA/phoneme inventory (~60–75 symbols) + specials (`<pad>`, `<sil>`, `<wb>` word boundary, punctuation classes) | Segmental content |
| `tone_id` | `0` = none (silence/punctuation), `1–6` = *ngang, huyền, sắc, hỏi, ngã, nặng* | Syllable tone, copied onto every phoneme of the syllable |
| `syl_pos` | `0` = onset, `1` = medial/nucleus, `2` = coda, `3` = non-syllabic | Lets the model place the tone contour within the syllable (e.g., the *ngã* glottal break, the *nặng* final drop) |

**Why copy tone onto every phoneme:** Vietnamese tone is a syllable-level contour spanning the rhyme. Giving every phoneme the tone plus its structural slot is cheap (two small embeddings) and avoids a separate syllable encoder.

`syl_pos` is a cheap hypothesis; Spike B1 ablates it (with vs. without) on tone accuracy.

### 3.4 Chunking
- Split on sentence punctuation, then on clause punctuation (`,` `;` `:`) if a sentence exceeds the chunk cap.
- **Short first chunk:** the first chunk of any request is capped to roughly 10 syllables (≈ 2 s of audio) at the nearest clause or word boundary, so time-to-first-audio does not depend on sentence length (see §7.3).
- Hard cap per chunk: 256 tokens (tunable; only matters for pathological input).

---

## 4. Acoustic Model

FastSpeech 2–style non-autoregressive backbone feeding a differentiable source-filter synthesizer, adapted from the Apache-2.0 `n4ze3m/tiny-voca` codebase. Single speaker: there is **no `voice_id` input** in V1.

### 4.1 Block Diagram

```
 phoneme_id ─► Emb ─┐
 tone_id    ─► Emb ─┼─(sum)─► Encoder (4× Transformer/FFT block) ─► H_phone [T × d]
 syl_pos    ─► Emb ─┘                                                    │
                                                                         ▼
                                          Variance Adaptor (phoneme level)
                                          • duration predictor  → d_i (frames)
                                            (scale sil/punct by pause, all by 1/speed;
                                             cumulative rounding, clamp non-sil ≥ 1)
                                                    │
                                                    ▼
                                          Length Regulator  (CumSum + Gather)
                                                    │
                                                    ▼  H_frame [N × d]  (+ frame position-in-phoneme)
                                          Variance Adaptor (frame level)
                                          • log-F0 predictor     + pitch_shift (semitones)
                                          • voicing probability
                                          • energy predictor
                                                    │  (embedded back into H_frame)
                                                    ▼
                                          Decoder (2× Transformer/FFT block)
                                                    │
                                                    ▼  per-frame control params
                                          DSP Source-Filter Synthesizer
                                                    │
                                                    ▼  waveform [N × 256 samples]
```

### 4.2 Why Frame-Level F0 (not phoneme-level)
FastSpeech 2 often predicts pitch per phoneme. That is not enough for Vietnamese: a single rhyme carries a rising, falling, dipping, or broken contour. F0 is therefore predicted **per frame after length regulation**, conditioned on tone and position-in-phoneme. This is the single most important deviation from an English design.

### 4.3 Parameter Budget (initial; confirmed by Spike A)

| Component | Config | Approx. params |
|---|---|---|
| Embeddings (phoneme, tone, syl_pos) | d = 192 | ~0.02M |
| Encoder | 4 blocks, d = 192, 2 heads, conv-FFN 768 | ~1.8M |
| Duration predictor | 2× conv1d (k = 3) + linear | ~0.2M |
| Frame-level predictors (F0, voicing, energy) | shared 2× conv1d trunk + 3 heads | ~0.25M |
| Decoder | 2 blocks, d = 192 | ~0.9M |
| Output projection to DSP controls | linear | ~0.02M |
| DSP synthesizer | learned filters/tables | ~0.025–0.03M |
| **Total** | | **~3.2M** (headroom to ~4.5–5M if quality needs it and Spike A allows) |

Start small (or match `tiny-voca`'s ~4.5M config if Spike A confirms ≤ 7 MB FP16 and RTF headroom). Width/depth increases only if Spike B1 shows a quality gap that capacity can plausibly fix *and* Spike A shows speed/size headroom.

### 4.4 Waveform Head (Spike B0 Decision: Vocos-1M iSTFT)
Spike B0 compared four oracle copy-synthesis heads on `Mai Anh` (45 min train, 68 held-out eval clips including all 6 tones and stop-coda pairs):

| Head | Params | Held-out Mel L1 | General CER | Ear Verdict |
|---|---:|---:|---:|---|
| 25.8k Cepstral `SourceFilter` (spectral-only) | 25.8k | `0.2558` | `0.18%` | Audible static noise on voiced words |
| 25.8k Cepstral `SourceFilter` (+ MPD/MRD GAN) | 25.8k | `0.2896` | `0.00%` | Much cleaner, but residual static on `r/s` fricatives and occasional *hỏi* |
| 125k Direct-Bin `SourceFilter` (+ MPD/MRD GAN) | 125k | `0.2631` | `0.07%` | Lowest STFT loss (`0.8587`), still less natural than Vocos |
| **Vocos-1M iSTFT (+ MPD/MRD GAN)** | **~1.0–1.47M** | **`0.2252`** | **`0.13%`** | **Best to ear (zero static noise)** |

**V1 decision:** Adopt the **Vocos-1M ConvNeXt + fixed-kernel `conv_transpose1d` iSTFT head** (zero `DFT` ONNX ops; pre-benchmarked in Spike A at `RTF = 0.0106` on 1 native thread, ~94× real time, with total FP16-stored model + backbone ~8–10 MB Brotli—within the ≤ 15 MB total browser download budget alongside default ORT-web and < 50 KB G2P).

> **Known limitation (to track post-Spike B1):** Because standard Vocos predicts unconstrained `1024`-sample (`42.7 ms`) iSTFT phase without a pitch-locked oscillator, it exhibits a mild **room-echo / "large hall"** quality compared to dry source-filter audio. Keep this noted for Phase 1 refinement (e.g., shorter `512`-sample iSTFT window, longer GAN training, or pitch-harmonic conditioning into Vocos).

### 4.5 Runtime Controls

| Control | Mechanism | Range (V1) |
|---|---|---|
| `speed` | Divide predicted durations before length regulation; use **cumulative rounding** and clamp non-silent tokens (`tone_id != 0` or phoneme) to `≥ 1` frame so fast speech does not drop short stop codas (`-p, -t, -c`) | 0.7–1.5 |
| `pitchShift` | Add semitones to predicted log-F0 (contours are preserved) | −4 to +4 st |
| `pause` | Scale predicted durations **only where `tone_id == 0`** (silence/punctuation mask inside the ONNX graph) | 0.5–2.0 |

All three are model inputs (`float32[1]`), so output is strictly deterministic for the same text and settings.

---

## 5. Training

### 5.1 Data

| Use | Source | Notes |
|---|---|---|
| Spike B0 (oracle DSP) | 1–2 h clean Northern female 24 kHz audio (either `VieNeu-TTS` teacher clips or cleanest single speaker from `VieNeu-TTS-140h`) | Only needs clean audio + F0/mel; validates DSP physics in ~2 h on GB10 |
| Spike B1 | 5–10 h single Northern female, 24 kHz | Cleanest legal (Apache-2.0) single speaker—likely `VieNeu-TTS` local distillation |
| V1 | 15–20 h single Northern female, 24 kHz | Same legal source scaled up |

**Dataset reality check (verified in Spike C, Day 0):**
- **`pnnbao-ump/VieNeu-TTS-140h` (Apache-2.0, 24 kHz):** Contains 193 speakers (~46 h female total across dozens of speakers), so it likely does *not* have a 15–20 h single female speaker. Check the exact speaker histogram in 10 minutes on Day 0.
- **`pnnbao-ump/VieNeu-TTS` teacher distillation (Apache-2.0):** Primary legal path if no real 15–20 h single speaker exists. Generating 10–20 h locally on the GB10 GPU is free, fast, and produces studio-consistent acoustics with zero mic/room drift—which makes MAS alignment converge much faster (the same reason `n4ze3m/tiny-voca` trained from scratch on 18 h of synthetic speech). Filter generated clips with `PhoWhisper` CER, silence bounds, and clipping checks. Teacher CER/tone accuracy measured on Day 0 serves as the ceiling reference.
- **`infoRe` / `25hours_single`:** Widely used 25 h Northern female corpus, but has an **unknown/proprietary license**. Do not ship V1 weights trained on it.

**Multi-speaker pretraining is deferred.** Try it only if the single-speaker model plateaus.

### 5.2 Alignment: Offline CTC Forced Alignment (Adopted from `tiny-voca`)
Inspection of `n4ze3m/tiny-voca` (`align.py`) showed that learned Gaussian/MAS alignment collapses at the ~3–5M parameter scale (BOS/space tokens absorb frames). We therefore adopt `tiny-voca`'s proven **offline CTC forced alignment** pipeline:
- Run Apache-2.0 `facebook/wav2vec2-lv-60-espeak-cv-ft` + `torchaudio.functional.forced_align` (training-data annotation only; never exported).
- Combine phoneme onset times with acoustic energy silence detection to assign pause frames strictly to explicit pause-capable tokens (`<bos>`, `<eos>`, punctuation, `<sp>`).
- **Automated bad-pause filter:** Automatically reject/skip teacher clips with unexpected interior silence (`≥ 100 ms`) on a plain `<sp>` boundary inside a short unpunctuated phrase, preventing stochastic teacher hesitations from entering training data.

### 5.3 Pitch Targets
Frame-level F0 is extracted at a 256-sample hop on the GB10 GPU using pure-PyTorch **`RMVPE`** or **`torchfcpe` (`FCPE`)**—avoiding `pyworld` (which has `aarch64` build friction and performs worse on creaky/glottalized speech). F0 is converted to log-F0 with a voiced/unvoiced flag and normalized per speaker.

**Mandatory Day-1 check (Spike B0):** Inspect extracted F0 and voicing flags on glottalized *ngã* and *nặng* minimal pairs before training. Pitch trackers frequently halve F0 or mark glottal creak as unvoiced (`0 Hz`); verify interpolation and aperiodicity targets handle this cleanly.

### 5.4 Losses

| Stage | Loss |
|---|---|
| Default | Multi-resolution STFT loss + **log-mel L1** (required for MAS stability) + L1 on log-duration, log-F0, voicing, energy + alignment loss (CTC/forward-sum + binarization KL) |
| Only if buzz or metallic artifacts remain after DSP fallback rungs | Add a lightweight multi-period/multi-resolution discriminator (training-only) |

Starting without a GAN keeps training stable and fast; a 5–10 h Spike B1 run should finish in a few hours on GB10.

### 5.5 Export
- PyTorch → ONNX (opset 17), with dynamic `T` (tokens) and `N` (frames).
- Length regulator uses cumulative duration rounding + `CumSum` + `Gather` so it exports cleanly without dynamic loops.
- Deterministic noise table bundled as an initializer/buffer (or deterministic PRNG) for exact reproducibility.
- Parity test: ONNX vs. PyTorch output on the evaluation set (max abs waveform difference, identical durations, bit-exact repeat runs).
- Precision is chosen by measurement, not assumption (see §7.2).

---

## 6. ONNX Model Interface (V1)

| Input | Type | Shape |
|---|---|---|
| `phoneme_ids` | int64 | [1, T] |
| `tone_ids` | int64 | [1, T] |
| `syl_pos` | int64 | [1, T] |
| `speed` | float32 | [1] |
| `pitch_shift` | float32 | [1] |
| `pause` | float32 | [1] |

| Output | Type | Shape |
|---|---|---|
| `audio` | float32 | [1, N × 256] |
| `durations` | int64 | [1, T] (frames per token; used for word/sentence timing callbacks) |

---

## 7. Browser Runtime

### 7.1 Threads
- **Web Worker:** front-end (normalizer + rule-based VI G2P) + ONNX inference. The UI thread never blocks.
- **Main thread:** `AudioContext` + `AudioWorklet` ring buffer for gapless playback of chunk N while chunk N+1 is synthesized.
- **Single WASM thread by default.** Multi-threaded WASM requires cross-origin isolation (COOP/COEP headers), which many integrators cannot set. It is an opt-in optimization, not a requirement.

### 7.2 Precision and Size
Candidates benchmarked in Spike A:

| Variant | Weights size (3.2–4.5M params) | Notes |
|---|---|---|
| FP32 | ~13–18 MB | Baseline |
| FP16-stored weights + `Cast(FP16→FP32)` compute | ~6.5–9 MB (~5.5–8 MB compressed) | Halves download with ~zero quality risk; keeps fast FP32 WASM SIMD kernels. **Measure Safari/iOS cold-start peak RAM** from load-time dequantization. |
| INT8 dynamic (Transformer only, DSP head FP32) | ~3.5–4.5 MB | Use only if measured faster in WASM *and* passes listening checks |

Note: FP16 weights barely compress under Gzip/Brotli, and ORT-web CPU/WASM does not accelerate native FP16 math—so always keep compute in FP32 (or benchmarked INT8).

**Download budget** (all compressed Brotli/Gzip transfer sizes, measured in Spike A):

| Item | Budget / Expected |
|---|---|
| Model (FP16-stored, ≤ 3.5–4M params) | ≤ 7 MB |
| Rule-based VI G2P + JSON overrides | ≤ 100 KB |
| `onnxruntime-web` WASM + JS (default build) | ~3.5–5 MB compressed |
| SDK JS | ≤ 100 KB |
| **Total** | **~9.5–12.5 MB (target ≤ 15 MB)** |

Dropping `sea_g2p.bin` keeps the default `onnxruntime-web` build comfortably within 15 MB compressed, avoiding the maintenance cost of a custom Emscripten ORT build unless a larger Vocos head pushes the total over budget.

### 7.3 Latency Model
For a chunk with audio duration *D*:

`latency(chunk) ≈ G2P time + RTF × D + worker↔main transfer`

With the short first chunk (D ≈ 2 s) and RTF 0.10–0.15, synthesis takes about 200–300 ms. That is why the TTFA target is **≤ 300 ms warm** (model already loaded and the session warmed). Cold start (fetch from cache, create the session, warm-up run) and mobile peak memory are measured and reported separately.

A session warm-up (a dummy inference at load) is part of `create()`, so the first real call does not pay JIT or allocation costs.

### 7.4 Caching
Model weights (and optional override JSON) are stored in Cache Storage, keyed by content hash, so updates invalidate cleanly. Offline playback works after the first load.

---

## 8. Evaluation Harness (the iteration engine)

One command scores any checkpoint on the local GB10 and writes a row to a results table plus audio to a static listening page.

### 8.1 Automatic Metrics (every checkpoint)

| Metric | Definition | Why |
|---|---|---|
| **CER (with diacritics)** | `vinai/PhoWhisper` (medium or large) transcript vs. input text, diacritics kept | Tone errors appear as wrong diacritics; runs fast locally on GB10 |
| **Relative CER** | `CER(synth) − CER(reference recordings of the same speaker)` | Removes ASR bias; the absolute number is meaningless alone |
| **Tone accuracy** | % of target syllables in **carrier-sentence** minimal pairs whose diacritic is recognized correctly by `PhoWhisper`, cross-checked against extracted F0 contours | Directly measures the core claim without Whisper LM hallucination on isolated syllables |
| **Artifact proxy (UTMOS)** | UTMOS score (acoustic smoothness only) | Cheap trend signal for buzz/metallic artifacts; **not** valid for Vietnamese tone accuracy (UTMOS is English-trained) |
| **RTF** | Local ONNX CPU 1-thread RTF (regression tracker only) + real browser WASM RTF at gates | Local Cortex-X925 (`aarch64`) RTF catches regressions, but Safari/iOS WASM must be measured on real devices |

### 8.2 Fixed Evaluation Sets
- **Tone minimal pairs (~60 target syllables in neutral carrier sentences):** e.g., `"Từ tiếp theo là ma / mà / má / mả / mã / mạ."`, `"Đọc rõ chữ ba / bà / bá / bả / bã / bạ."`, across onsets and codas, especially *ngã* vs. *hỏi* and *nặng* with stop codas (*-p, -t, -c, -ch*). Never evaluate minimal pairs as isolated single words through an ASR.
- **Normalization set (~50 sentences):** numbers, dates, currency, percentages, abbreviations.
- **General set (~100 sentences):** news, dialogue, long sentences, questions.

### 8.3 Human Checks (decision gates only)
- **Blind A/B preference:** 5–10 native Northern listeners, ~20 sentence pairs, compared against **Piper `vi_VN-vais1000-medium`** (~30–60 MB, 22.05 kHz—the reliable browser baseline; smaller Piper `vi_VN` checkpoints are 16 kHz and have known WASM runtime errors).
- **Small MOS test:** only for the final V1 sign-off.

---

## 9. Phase 0 Spikes (4–5 Day Local GB10 Plan)

| Spike | Question | Method | Budget | Kill / pivot signal |
|---|---|---|---|---|
| **C: Env & data ceiling** | Does PyTorch CUDA work cleanly on GB10 (`aarch64`), and what is our best legal data path? | Verify GB10 CUDA env; inspect `VieNeu-TTS-140h` speaker duration histogram; generate & score 200 `VieNeu-TTS` (Apache-2.0) clips with `PhoWhisper` | Day 0 (2–4 h) | Poor teacher CER/tones *and* no legal 15–20 h single-speaker source → re-scope data before any model work |
| **A: Speed & ops** | Does the adapted `tiny-voca` graph run fast enough in browsers, and do all ops work in WASM? | Export §4 model (plus ~1M Vocos-style alternative) with **random weights**; run in ORT-web WASM 1-thread on Chrome desktop, Safari iOS, mid-range Android; measure sizes & RAM | Day 1 (1 day) | RTF > 0.20 on reference iPhone, Safari OOM, or unsupported ops → shrink or redesign before training |
| **B0: Oracle DSP copy-synthesis** | Can the ~25k DSP head physically render glottalized *ngã*/*nặng* given ground-truth mel + F0? | Audit `RMVPE` vs. `torchfcpe` on *ngã*/*nặng*; train **only** the DSP head (+ tiny mapper) on 1–2 h Northern female audio | Day 1 (2–4 h on GB10) | Buzzy/metallic *ngã*/*nặng* under oracle inputs → immediately test §4.4 fallback rungs (per-band aperiodicity → learned harmonics → Vocos-1M) before full TTS |
| **B1: End-to-end tone quality** | Can the full ~3.2–4.5M model render all 6 tones cleanly from text? | Build parity-tested Python/TS rule-based G2P + eval harness; train on 5–10 h single female voice (MAS, no GAN); ablate `syl_pos` | Days 2–4 (~2 days) | Tone accuracy far below reference recordings or fails after approved fallbacks → stop |

**Gate to Phase 1:** C, A, B0, and B1 pass, and blind native listeners prefer the Spike B1 model over Piper `vi_VN-vais1000-medium` (or rate it on par at less than half the size).

---

## 10. Deferred (Later)

Kept out of V1 deliberately. The architecture does not block them.

| Item | Path when needed |
|---|---|
| More voices | Add a `voice_id` embedding; multi-speaker pretraining |
| Southern / Central dialects | Deterministic dialect rewrite rules in the rule-based G2P (e.g., Southern *hỏi*/*ngã* merge, initial and coda shifts), then retrain with dialect-matched tokens |
| English code-switching | Optional English G2P branch + English-bearing training data; `tone_id = 0` for English phonemes |
| WebGPU backend | Progressive enhancement; WASM remains the guaranteed path |
| Multi-threaded WASM | Opt-in when the host page is cross-origin isolated |
| Sub-sentence streaming | Chunked decoder over the frame sequence; only if the TTFA target cannot be met otherwise |
