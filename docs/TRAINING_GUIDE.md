# Training TinyVoca-Vi on your own voice, step by step

This guide takes you from recordings of one speaker to a 14 MB ONNX voice that runs in the browser. It describes what we did for v0.2.3, and what changes when the audio is real human speech instead of synthetic. Read [`ARCHITECTURE_LAYERS.md`](ARCHITECTURE_LAYERS.md) first if you want to know what each part does.

**What we have and have not tested.** The pipeline below ran end to end on synthetic speech (VoxCPM2 and earlier teachers). We have not yet trained on a human recording. Steps that only apply to human audio (2, 3 and parts of 4) are our recommendations, not a tested recipe. Where a step needs something the repo does not ship, it says so (see §Known gaps).

**Time and hardware (v0.2.3):** about 10 h of audio (two voices), 26,000 steps, 53 minutes on one NVIDIA GB10. Alignment and feature extraction need a GPU. Generating audio was the slow part for synthetic data (about 5 h per voice); with recordings, collecting and cleaning is.

Contents: 0 Setup · 1 Plan the data · 2 Prepare the audio · 3 Write the manifest · 4 Check the clips · 5 Align and extract features · 6 Oracle test · 7 Train · 8 Evaluate · 9 Export · 10 Browser test · 11 Publish · 12 Troubleshooting · Known gaps

---

## 0. Setup

```bash
git clone https://github.com/datmt/tiny-voca-vi.git && cd tiny-voca-vi
python3 -m venv .venv && .venv/bin/pip install -e ".[train]"
mkdir -p refs && git clone https://github.com/n4ze3m/tiny-voca.git refs/tiny-voca
```

- The scripts import losses and training helpers from `tiny_voca` (`tiny_voca.losses`, `tiny_voca.train`, `tiny_voca.model`). They look for it in `refs/tiny-voca/src`. We used upstream commit `61b258f`; it is not pinned in this repo.
- Models downloaded from Hugging Face on first use: `facebook/wav2vec2-lv-60-espeak-cv-ft` (aligner) and `vinai/PhoWhisper-medium` (checks and evaluation; the repository may require you to accept its terms).
- Several scripts contain absolute paths from our machine (`/home/dat/data/code/viii/...`). Search for them and change them (see Known gaps).

## 1. Plan the data

| Decision | Recommendation | Why |
|---|---|---|
| Speakers | One clean, consistent speaker per voice | Mixed accents in one voice cost us time in the VoxCPM2 run: some clips were Southern, some Northern |
| Amount | About 5 h per voice | What v0.2 to v0.2.3 used. Real speech varies more than synthetic speech, so more is better |
| Clip length | One sentence, 1 to 14 s | The aligner accepts 40 to 1,400 frames (0.4 to 15 s) and at most 256 tokens |
| Text | The exact words spoken, with punctuation where the speaker paused | Commas teach pauses. A pause without a comma gets the clip rejected (§5) |
| Content | Varied sentences, numbers, names, and every tone and ending | Coverage matters more than hours: a word pair never heard gets guessed |
| Format | Mono, 24 kHz, 16-bit WAV | What the pipeline reads |
| Rights | Written consent and a licence that allows a public model | See §11. Do not skip this |

Dialect: the G2P here is Northern Vietnamese. Other dialects need rewrite rules (`g2p.py`) as well as data.

## 2. Prepare the audio

*Not part of the repo; a suggested chain.* The goal is clean, even, single-sentence clips at 24 kHz.

```bash
# mono, 24 kHz, remove rumble, even loudness (check the result by ear)
ffmpeg -i in.wav -ac 1 -ar 24000 \
  -af "highpass=f=70,loudnorm=I=-23:TP=-2:LRA=7" -c:a pcm_s16le out.wav
```

- Cut recordings into sentence clips (an editor such as Audacity, or a forced-alignment tool). Trim long silences at the ends; leave 100 to 300 ms.
- Remove clicks, breaths that are not part of the sentence, background noise and reverb. A mild denoise helps; strong denoising adds artefacts that the model will copy.
- Never apply pitch correction, strong compression or effects. **The model copies what it hears**, including processing artefacts. In our work an "auto-tuned" quality in the teacher audio was inherited by the model and could not be removed downstream.
- Keep a clip log (source, date) so bad clips can be traced.

## 3. Write the manifest

One JSON object per line in `data/<voice>/raw_manifest.jsonl`:

```json
{"id": "spk1_000001", "text": "Hôm nay thời tiết Hà Nội mát mẻ, nắng nhẹ.", "wav": "/abs/path/spk1_000001.wav", "duration_sec": 4.12, "peak": 0.91, "rms": 0.052, "voice": "spk1"}
```

`wav` must be a 24 kHz mono file; `peak` and `rms` are for your own filtering. The text is passed through the normalizer, so write it the way a person would (digits are fine).

## 4. Check the clips

Even with human transcripts, check. `scripts/voxcpm_check.py` is the template: it flags clips and **does not delete anything** (clean clips go to `raw_manifest.jsonl`, suspect ones to `flagged.jsonl` and a `review.html` you can listen through). It uses:

- a Vietnamese ASR (`PhoWhisper-medium`) to flag missing words, different transcripts and odd speaking rate;
- a speaker-embedding model (`microsoft/wavlm-base-plus-sv`) to flag a different voice;
- `mark_pauses()`, which adds a comma where the speaker really paused.

Treat ASR as a loose filter only. It is unreliable for Vietnamese, and it can wrongly flag correct clips. **Listen to what it flags.** For human recordings your transcript is the authority; use the ASR to find clips where the transcript and audio disagree.

Why `mark_pauses` matters: if a speaker pauses where the text has no comma, the aligner cannot place a pause token and the clip is rejected (`bad_sp_pause_frames = 14`, about 150 ms). In the VoxCPM2 data 64 to 65% of clips needed a comma added. Human speakers will probably need it too. The original text is kept in `source_text`.

The script as it stands is tied to our voices (paths to reference clips, a fixed list of names); adapt those lines.

## 5. Align and extract features

```bash
.venv/bin/python scripts/v02_prepare_voice.py \
  --voice spk1 --voice-tag spk1 \
  --out-dir data/spk1 --target-hours 0
```

`--target-hours 0` means "use what is in `raw_manifest.jsonl`, generate nothing" (the generation code only runs when the manifest holds less than the target). The script:

1. phonemizes the text;
2. force-aligns it to the audio with the CTC model and finds pauses;
3. drops clips with an unexpected long pause, a failed alignment or a length outside 40 to 1,400 frames;
4. extracts the 80-bin log-mel, F0 (`torchfcpe`, 50 to 600 Hz), voicing and energy;
5. writes `train_aligned.pt`, `val_aligned.pt` (3% of clips, at least 64) and `prep_stats.json`.

Read `prep_stats.json`: `align_fail` and `bad_sp_pause_dropped` should be a small share of the clips. A large `bad_sp_pause_dropped` means pauses without commas (go back to §4). Large `align_fail` means transcripts that do not match the audio.

## 6. Oracle test (recommended before the full run)

`scripts/voxcpm_oracle.py` trains only the vocoder on your real durations and pitch (about 14,000 steps) and compares its output with the recordings. If this sounds wrong, **the data is the limit**, not the model; fix the audio before spending the full training time. The script points at our two voices' data folders; change `data/...` paths to yours.

## 7. Train

Copy `scripts/voxcpm_train_2voice.py` to a new file and edit:

- `VOICE_SPECS`: `(voice_id, name, path_to_train_aligned.pt)` for each voice;
- in `main`, `ViModelConfig(n_voices=..., voices=(...), ...)`;
- the default `--out-dir` and the evaluation report path.

```bash
.venv/bin/python scripts/<your_train>.py --out-dir artifacts/spk1 --eval-report eval/eval_set.json
```

Recipe (unchanged from v0.2): 26,000 steps, learning rate 4e-4 with cosine decay, a GAN joins at step 12,000, periodic checkpoints. Set `HF_HOME` and `HF_HUB_OFFLINE=1` if the evaluation model is already in your cache.

Smoke test first: run a few dozen steps (edit `--steps 40 --gan-start 20`) to prove the whole chain, including the evaluation and ONNX export, before committing an hour.

To teach the model extra words or sounds later, fine-tune instead of retraining: `scripts/v021_finetune.py` is the template (a small learning rate, the original data kept in the mix).

## 8. Evaluate

`evaluate_all_voices` needs an evaluation set, a JSON file with an `items` list. The repo ships ours as `eval/eval_set.json` (68 items). Each item has:

```json
{"id": "tone_000_ma_ngang", "category": "tone_minimal_pair", "text": "Từ tiếp theo là ma.", "target_word": "ma", "target_tone": "ngang"}
```

`category` is `general` (full sentences, scored by CER), `tone_minimal_pair` or `stop_coda_pair` (a target word in a carrier sentence, scored by whether the ASR hears the intended tone).

Outputs in the output folder: `eval_wav_v<N>/` (one WAV per item per voice), `eval_report.json` and `index.html` (a listening page).

Read the numbers with care:

- ASR scores are **lower bounds** and have their own biases; use them to compare variants, not as an absolute grade.
- Per-tone numbers rest on a handful of words each. In v0.2.3 the female *hỏi* score was 33%, yet the same voice sounded fine on listening.
- **Listen.** In every release of this project the listener's complaint (echo, flat stress, pauses, auto-tune) was right before any metric showed it.

## 9. Export

The export is part of the trainer (`export_and_bench_onnx`). For release, `scripts/voxcpm_release.py` shows the sequence: export with `min_pause=True` (minimum pauses at punctuation), then score the ONNX file itself with the same ASR, and write sample WAVs.

Checks every export must pass (printed by the benchmark):

- durations identical to the PyTorch model (`dur_exact`);
- repeat runs give identical audio;
- no `DFT` operators (they do not run well in the browser);
- the FP16 file size is about 14 MB (12.4 MB Brotli) and the single-thread real-time factor is about 0.013.

## 10. Browser test

1. Put the ONNX file in `web/assets/` (it is git-ignored).
2. Set the model path in `web/worker.js` (`MODEL_URL`) and add a model entry in `web/index.html`; for a model with different voices, change the voice buttons (see how v0.2.3 does it with `renderVoices`).
3. Bump the `?v=` query on the scripts so returning visitors do not mix old and new files.
4. Serve `web/` and test in a real browser: load, speak, both voices, all controls, no console errors. Compare the browser audio with the Python ONNX output: the difference should be tiny (we saw a maximum of 0.0005 to 0.001).

## 11. Publish

- Check consent and licences **before** anything leaves your machine: raw audio, transcripts, checkpoints and ONNX weights derived from a restricted dataset must not be published.
- Public weights should come only from sources whose terms allow it (Apache-2.0, BSD, CC BY-SA text, or audio you hold the rights to).
- Order: the model file first, then the demo, then the code. Upload the model before the demo that refers to it.
- State the scores plainly in the model card, including weak spots, and what the audio was.

## 12. Troubleshooting

| Symptom | Likely cause | Try |
|---|---|---|
| Most clips dropped at §5 | pauses without commas, or wrong transcripts | `mark_pauses`, check transcripts |
| Commas skipped in speech | the speaker did not pause there in training | minimum pauses in the export (already on in the release script) |
| A word pair has a short pause or drawl | pair never seen in training | add clips with it; coverage-driven selection (`voxcpm2_recipe.md`) |
| "Auto-tuned" or metallic sound | the training audio, or the pitch or voicing contour | run the oracle (§6); listen to the recordings; see `voxcpm2_recipe.md` |
| Echo or reverb | vocoder phase | HN-Vocos should prevent it; check the config uses `hn_vocos` |
| Static on *s, r, x* | missing residual path | same |
| Foreign words spelled out | front-end | `lexicon.py`, `en_lexicon.txt` |
| Mel loss improves but it sounds worse | loss does not predict quality | trust the listening page |

## Known gaps (as of v0.2.3)

These stop the repo from being copy-and-run. Contributions welcome.

1. **Absolute paths.** `voxcpm_train_2voice.py`, `voxcpm_check.py`, `voxcpm_release.py`, `voxcpm_oracle.py` and others contain paths from the author's machine.
2. **`refs/tiny-voca` is an external clone** and is not pinned to a commit.
3. **Scripts are copies, not a library.** There is no single "train this voice" command; you copy and edit a script (`voxcpm_train_2voice.py`).
4. **No tool for cutting long recordings into clips** and no checked human-recording example yet.
5. **The evaluation set is small** (68 items) and scored by an ASR that is unreliable for Vietnamese.
6. **Only Northern Vietnamese** is supported by the G2P.
