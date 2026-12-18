#!/usr/bin/env bash
# Generate, check and align the sư tử fine-tune clips for both voices.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export HF_HOME="${HF_HOME:-/data/hf_cache}"
docker rm -f voxcpm-gen >/dev/null 2>&1 || true
docker run --rm --name voxcpm-gen --device nvidia.com/gpu=all --network none \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e USER=dat -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -e LIMIT=0 -e HOURS=99 \
  -v /data/code/voxcpm-demo/data/hf:/hf \
  -v /data/code/voxcpm-demo/data/voices:/voices:ro \
  -v "$ROOT/data:$ROOT/data" \
  -v "$ROOT/scripts/voxcpm_sutu_generate.py:/app/voxcpm_generate.py:ro" \
  voxcpm-demo python -u voxcpm_generate.py
export HF_HUB_OFFLINE=1
.venv/bin/python -u scripts/voxcpm_sutu_check.py sutu_male1 sutu_female2
for voice in sutu_male1 sutu_female2; do
  .venv/bin/python -u scripts/v02_prepare_voice.py --voice "$voice" --voice-tag "$voice" \
    --out-dir "data/voxcpm_$voice" --target-hours 0
done
echo "ALL DONE"
