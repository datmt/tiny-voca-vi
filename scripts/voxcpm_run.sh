#!/usr/bin/env bash
# Generate, check and align both VoxCPM2 voices. Safe to re-run; generation resumes.
# Pilot: LIMIT=20 scripts/voxcpm_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export HF_HOME="${HF_HOME:-/data/hf_cache}"

[ -f data/voxcpm_text/female2.jsonl ] || .venv/bin/python scripts/voxcpm_sentences.py

docker rm -f voxcpm-gen >/dev/null 2>&1 || true
docker run --rm --name voxcpm-gen --device nvidia.com/gpu=all --network none \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=dat -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -e LIMIT="${LIMIT:-0}" -e HOURS="${HOURS:-5.2}" \
  -v /data/code/voxcpm-demo/data/hf:/hf \
  -v /data/code/voxcpm-demo/data/voices:/voices:ro \
  -v "$ROOT/data:$ROOT/data" \
  -v "$ROOT/scripts/voxcpm_generate.py:/app/voxcpm_generate.py:ro" \
  voxcpm-demo python -u voxcpm_generate.py

# Offline: PhoWhisper is used from the local cache (the repo is gated upstream now).
export HF_HUB_OFFLINE=1
.venv/bin/python -u scripts/voxcpm_check.py male1 female2
for voice in male1 female2; do
  # --target-hours 0 means: align what is in raw_manifest.jsonl, synthesize nothing.
  .venv/bin/python -u scripts/v02_prepare_voice.py --voice "$voice" --voice-tag "$voice" \
    --out-dir "data/voxcpm_$voice" --target-hours 0
done
echo "ALL DONE"
