# Recipe: training TinyVoca-Vi on VoxCPM2 speech (v0.2.3)

How the v0.2.3 male + female model was built, what it scored, and what we learned. All steps are scripts in `scripts/`.

## Approach

1. **Text.** Vietnamese Wikipedia sentences plus number sentences (`voxcpm_sentences.py`).
2. **Reference voices.** Candidate Northern male and female clips were generated with VoxCPM2 and picked by ear (male-1, female-2). Whisper was not used to choose: it is unreliable for Vietnamese. Each voice is cloned from its reference clip plus transcript (`voxcpm_generate.py`).
3. **Pauses.** VoxCPM2 pauses without a comma in about 64% of clips, and the aligner rejects those (`bad_sp_pause_frames=14`). `mark_pauses()` adds commas at the real pauses and keeps the original text.
4. **"linh" after "trăm".** VoxCPM2 drops the word in *ba trăm linh năm*. A comma before *linh* in the generation text and the training text keeps it.
5. **Checks** (`voxcpm_check.py`). PhoWhisper-medium transcript, WavLM speaker similarity and length, used only to flag clips (22 of 4,088 male, 12 of 3,982 female). Final data: 4.98 h male, 5.02 h female.
6. **Training** (`voxcpm_train_2voice.py`). The v0.2 recipe, 26,000 steps, 2 voices (`voice_id` 0 male, 1 female). 53 min on one GB10.
7. **Export and score** (`voxcpm_release.py`). ONNX FP16 with `min_pause=True`, scored with PhoWhisper on the ONNX file itself.

Run the PhoWhisper steps with `HF_HOME=<cache> HF_HUB_OFFLINE=1` (the model is gated).

## Results

| | male | female |
|---|---|---|
| CER, general sentences | 0.62% | 0.21% |
| Tone accuracy (48 pairs) | 81.3% | 85.4% |
| Native RTF, 1 thread | 0.0129 | 0.0129 |

Model: 4.77M parameters, 14.33 MB (12.38 MB Brotli). The female *hỏi* pairs score 33%; per-tone numbers rest on few words.

## The "auto-tuned" quality

Listening reports a slight auto-tune effect, clearer on the male voice. Checks, in order:

- **Predicted pitch is not too flat.** Pitch std real vs predicted: 0.172 vs 0.177 (male), 0.184 vs 0.190 (female). Frame-to-frame change: 0.0299 vs 0.0304 and 0.0353 vs 0.0382.
- **The vocoder is not the cause.** An oracle (real durations and pitch, 14,000 steps of vocoder training, `voxcpm_oracle.py`) is within 0.2 to 0.7 dB of the recording in level and flatness in most bands. Some VoxCPM2 recordings already sound the same way, so the model inherits it from the teacher.
- **Pitch shift helps.** Measured pitch: male median 123 Hz (p5 to p95: 96 to 178), female 195 Hz (146 to 271). Raising the Pitch Shift slider in the demo hides the effect. In the 0 to +4 semitone sweep (`voxcpm_pitch_experiments.py`, through the released ONNX) the **female voice improves most as the shift goes up**; the male voice gains less. A guess for the male voice: at 96 to 180 Hz the harmonics sit close together, so a pulse-train vocoder's pitch steps may be easier to hear. This was not tested.
- **Pitch wobble did not become a fix.** The same script also adds slow drift (15 or 30 cents) or per-frame jitter (8 cents) to the vocoder pitch. None was chosen after listening, and nothing was exported.

## Recommendation

Keep v0.2.3 as published. For the female voice, try Pitch Shift +2 to +4 in the demo if the effect bothers you. A per-voice default shift or a quieter pitch contour in training would be a v0.2.4 task; neither was built.

## Reuse for another language

Same steps: pick a text corpus, create reference voices with VoxCPM2 and choose by ear (not by ASR for tonal languages), find where the teacher drops or adds words and fix it in the text, use an ASR only as a loose filter, then train.
