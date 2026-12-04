# Qwen2.5-0.5B-Instruct on D-Robotics RDK X3 (`bernoulli2` BPU)

Standalone C++17 + ARM NEON runtime and pre-compiled BPU `.bin` runner for `Qwen/Qwen2.5-0.5B-Instruct`.

## Files
- `CMakeLists.txt` & `src/` (`bpu_runner.hpp`, `cpu_mlp.hpp`, `qwen_engine.hpp`, `main.cpp`)
- `rdk_chat.py` — Offline ChatML terminal CLI (`--bucket s8|s1|s64`, `--spec-ngram`)
- `rdk_web.py` — Offline LAN Web ChatGPT-style UI (`--host 0.0.0.0 --port 8080`)
- `download_models.py` — Downloads release `.tar.gz` bundles (`bin/s8`, `bin/s1`, `bin/s64`, `weights_rdk/`)
- `setup_and_build.sh` — Downloads, compiles (`cmake`), and benchmarks in one step

## Quick Usage
```bash
python3 download_models.py --bucket s8
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
python3 rdk_web.py --host 0.0.0.0 --port 8080
```

## Direct Engine CLI Options
```bash
./build/qwen_rdk_engine \
  --cpu-weights weights_rdk/qwen25_cpu_q8row.bin \
  --cpu-mlps weights_rdk/qwen25_mlp_l02_03_05_q8row.bin \
  --bin-dir bin --s8-only --mode bench --n-prefill 64 --n-gen 64
```

