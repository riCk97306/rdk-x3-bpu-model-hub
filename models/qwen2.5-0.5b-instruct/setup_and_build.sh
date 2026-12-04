#!/usr/bin/env bash
set -euo pipefail

BUCKET="${1:-s8}"
REPO="${2:-riCk97306/rdk-x3-bpu-model-hub}"

# Also allow calling as: setup_and_build.sh owner/repo s8
if [[ "$BUCKET" == *"/"* ]]; then
  REPO="$BUCKET"
  BUCKET="${2:-s8}"
fi

echo "=== [1/3] Downloading compiled RDK X3 BPU model bundle ($BUCKET) ==="
python3 download_models.py --repo "$REPO" --bucket "$BUCKET"

echo "=== [2/3] Building C++17 BPU + ARM NEON inference engine ==="
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4

echo "=== [3/3] Quick smoke benchmark ==="
./build/qwen_rdk_engine --cpu-weights weights_rdk/qwen25_cpu_q8row.bin \
  --cpu-mlps weights_rdk/qwen25_mlp_l02_03_05_q8row.bin \
  --mode bench --s8-only --n-prefill 64 --n-gen 16

echo ""
echo "Build verified! Start chat UI with:"
echo "  python3 rdk_web.py --host 0.0.0.0 --port 8080"
echo "Or terminal chat with:"
echo "  python3 rdk_chat.py --bucket s8"

