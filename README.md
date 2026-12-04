<div align="center">

# RDK X3 BPU Model Hub (`rdk-x3-bpu-model-hub`)

**High-Accuracy, Low-Memory Offline LLM Inference on D-Robotics RDK X3 (`bernoulli2` BPU + ARM NEON C++17)**

[![Board](https://img.shields.io/badge/Hardware-D--Robotics%20RDK%20X3%20(4GB)-059669?style=for-the-badge)](https://developer.d-robotics.cc/)
[![BPU](https://img.shields.io/badge/BPU-Bernoulli2%20INT8%20(5%20TOPS)-0284c7?style=for-the-badge)](#architecture)
[![Runtime](https://img.shields.io/badge/Runtime-C%2B%2B17%20libdnn%20%2B%20ARM%20NEON-1e293b?style=for-the-badge)](models/qwen2.5-0.5b-instruct/)
[![License](https://img.shields.io/badge/License-Apache%202.0-f59e0b?style=for-the-badge)](LICENSE)

*Running **Qwen2.5-0.5B-Instruct** natively on the D-Robotics RDK X3 BPU with **96.7% FP16 accuracy retention** on Full ARC-Easy (`2,376` questions), **18.5× faster prompt prefill** than FP16 CPU, **5.1× lower RAM usage (`268–275 MB` RSS)**, and a self-hosted **ChatGPT-style LAN Web UI**.*

</div>

---

## Highlights (Original FP16 vs. RDK X3 Compiled BPU)

All hardware speed, latency, memory, and BPU accuracy numbers below were measured directly on a physical **D-Robotics RDK X3 (4 GB RAM)** board (no simulator numbers substituted):

| Benchmark | Original `FP16` | Compiled RDK X3 BPU | Retention / Speedup |
|---|---:|---:|---:|
| **Full ARC-Easy (2,376 Q)** | `59.76%` (`1,420/2,376`) | **`57.79%`** (`1,373/2,376`, `S=64`) | **96.70% retained** |
| **Full ARC-Challenge (1,172 Q)** | `33.36%` (`391/1,172`) | **`30.55%`** (`358/1,172`, `S=64`) | **91.58% retained** |
| **HellaSwag (500 Matched)** | `45.40%` (`227/500`) | **`42.80%`** (`214/500`, `S=64`) | **94.27% retained** |
| **WikiText-2 PPL (48 Chunks)** | `18.08` | **`26.73`** (`S=64`) / **`24.57`** (`S=8 Hybrid`) | `+6.50 PPL` (`S=8 Hybrid`) |
| **Prefill Speed (`pp64`, on RDK X3)** | `8.07 tok/s` (`llama.cpp FP16`) | **`149.10 tok/s`** (`S=64`) / `57.57` (`S=8`) | **18.5× faster** (`S=64`) |
| **Decode Speed (`tg64`, on RDK X3)** | `3.62 tok/s` (`llama.cpp FP16`) | **`10.23 tok/s`** (`S=1`) / **`8.43`** (`S=8`) | **2.83× faster** (`S=1`) |
| **TTFT Latency (`64` tok, on RDK X3)** | `7,935 ms` (`7.94 s`) | **`429 ms`** (`S=64`) / `1,112 ms` (`S=8`) | **18.5× faster** (`S=64`) |
| **Peak Process RAM (RSS on RDK X3)** | `1,375.1 MB` (`FP16`) / `1,462.5 MB` (`Q8_0`) | **`267.7–275.2 MB`** | **5.0×–5.5× less RAM** |

![8-Benchmark Scorecard](diagrams/06_full_scorecard_summary.png)

> **What is included in this repository?**
> This repository publishes the **production C++17 BPU + ARM NEON inference engine**, **CLI & LAN Web Chat interfaces**, **benchmark data**, and **pre-compiled BPU `.bin` + quantized CPU model bundles** via [GitHub Releases](https://github.com/riCk97306/rdk-x3-bpu-model-hub/releases). *(Offline model conversion & compiler toolchain scripts are kept private for now.)*

---

## Architecture

Running Transformers cleanly on D-Robotics `bernoulli2` (a 2D INT8 CNN accelerator with a `2048`-channel `Conv2d` limit and `~619 MB` BPU ION carveout) requires a **hybrid CPU + BPU architecture**:

![Hybrid BPU + ARM NEON Runtime Architecture](diagrams/01_hybrid_bpu_runtime_architecture.png)

### Core Engineering Features
1. **Zero-Fallback Static BPU Subgraphs (`72` subgraphs/bucket):** QKV, O-projection, and tiled SwiGLU MLPs execute on the `bernoulli2` BPU via zero-copy `libdnn` (`hbDNNInfer`) cached `SysMem` buffers.
2. **Three Runtime Execution Buckets (`S=1`, `S=8`, `S=64`):**
   - **`S=8` Hybrid (Default Chat):** `69/72` BPU subgraphs + `3` outlier-sensitive SwiGLU MLPs (`L02, L03, L05`) in ARM NEON `Q8_row` — `57.6 tok/s` prefill, `8.43 tok/s` decode (up to `13.57 tok/s` with lossless `--spec-ngram`), `275 MB` RSS.
   - **`S=1` Hybrid (Fast Decode):** `10.23 tok/s` decode (`97.7 ms/tok`), `268 MB` RSS.
   - **`S=64` Batch (Max Accuracy / Long Prefill):** `72/72` (100%) on BPU — `149.1 tok/s` prefill (`429 ms` TTFT on 64 tokens), `96.7%` ARC-Easy retention.
3. **Cache-Tiled Tied LM Head (`Q8_row` ARM NEON):** Groups `151,936 × 896` tied weights per vocabulary row (`136.9 MB`) for `0.999923` FP16 cosine similarity at `~22 ms/token`.
4. **Incremental Prefix KV Cache (`2048` Context) & Adaptive Full Reply:** Multi-turn conversations reuse already-computed KV states (`< 0.5–0.7 s` cached TTFT on follow-up turns), and **Adaptive Full Reply** automatically extends generation past the soft token budget if an answer isn't complete yet.

---

## Tested Benchmark Results

### 1. Accuracy & Perplexity (Original FP16 vs. RDK X3 BPU)
![Comprehensive Accuracy Comparison](diagrams/04_comprehensive_accuracy_original_vs_bpu.png)
![Accuracy and Calibration Ablation](diagrams/03_accuracy_ablation.png)

### 2. RDK X3 Hardware Speed, TTFT Latency & Memory Consumption
![Hardware Performance Original vs BPU](diagrams/05_speed_ttft_ram_original_vs_bpu.png)
![Speed and Memory Breakdown](diagrams/02_speed_memory_comparison.png)

<details>
<summary>Detailed RDK X3 Hardware & Accuracy Measurements (Click to expand)</summary>

| Metric | Original FP16 (`llama.cpp` RDK) | `llama.cpp Q8_0` | `llama.cpp Q4_0` | **BPU `S=1` Hybrid** | **BPU `S=8` Hybrid** | **BPU `S=64`** |
|---|---:|---:|---:|---:|---:|---:|
| **Prefill `pp64` (tok/s)** | `8.07` | `20.99` | `35.04` | `13.87` | `57.57` | **`149.10`** |
| **Prefill `pp128` (tok/s)** | `8.25` | `21.02` | `35.19` | `13.63` | `56.55` | **`135.73`** |
| **Decode `tg64` (tok/s)** | `3.62` | `12.39` | `15.77` | **`10.23`** | **`8.43`** | — |
| **TTFT `64` tok (ms)** | `7,935.2` | `3,048.4` | `1,826.5` | `4,614.7` | `1,111.7` | **`429.2`** |
| **TTFT `128` tok (ms)** | `15,509.3` | `6,090.1` | `3,637.1` | `9,391.2` | `2,263.6` | **`943.1`** |
| **Peak RSS (MB)** | `1,375.1` | `1,462.5` | `1,056.5` | `267.9` | `275.2` | **`267.7`** |

Raw JSON logs: [`benchmarks/comprehensive_pc_fp16.json`](benchmarks/comprehensive_pc_fp16.json), [`benchmarks/comprehensive_rdk_bpu.json`](benchmarks/comprehensive_rdk_bpu.json), [`benchmarks/final_rdk_benchmarks.json`](benchmarks/final_rdk_benchmarks.json).

</details>

---

## Web Chat & CLI Interfaces

Run an offline **ChatGPT-style web dashboard** accessible from any phone or PC on your Ethernet/Wi-Fi LAN (`http://<RDK_IP>:8080` & `https://<RDK_IP>:8080`), with persistent on-device SQLite chat history, instant `Max tokens` / `Adaptive Full Reply` controls, speculative `S=8` toggle, and live `S=1` / `S=8` / `S=64` BPU switching:

| Welcome Dashboard | Active Chat + Live BPU & Adaptive Switcher |
|---|---|
| ![Web Chat Welcome UI](diagrams/07_web_chat_welcome.png) | ![Web Chat Conversation UI](diagrams/08_web_chat_conversation.png) |

---

## Quick Start on RDK X3

### Prerequisites (on RDK X3 Ubuntu)
- D-Robotics RDK X3 (4 GB RAM) running official RDK OS with `/usr/include/dnn/hb_dnn.h` & `/usr/lib/hbbpu/libdnn.so`
- `cmake`, `g++` (C++17 + OpenMP + NEON), `python3` (`tokenizers` optional; pure-Python BPE fallback is built in!)

### 1. Clone & Download Pre-Compiled Model Bundle
```bash
git clone https://github.com/riCk97306/rdk-x3-bpu-model-hub.git
cd rdk-x3-bpu-model-hub/models/qwen2.5-0.5b-instruct

# Download the recommended S=8 Hybrid starter bundle from GitHub Releases (or pass "all" for s1 + s8 + s64)
python3 download_models.py --bucket s8
```

### 2. Build the C++17 BPU Engine
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```
*(Or run `bash setup_and_build.sh` to download, build, and run a smoke benchmark in one command.)*

### 3. Launch ChatGPT-Style LAN Web UI or Terminal CLI
```bash
# LAN Web Chat UI (HTTP + self-signed HTTPS on port 8080, chats saved to chats/history.db)
# Note: --host 0.0.0.0 is intended for trusted private LANs; use --host 127.0.0.1 (+ SSH tunnel) on untrusted networks.
python3 rdk_web.py --host 0.0.0.0 --port 8080

# Or Offline Terminal CLI Chat
python3 rdk_chat.py --bucket s8
python3 rdk_chat.py --bucket s8 --spec-ngram   # Lossless S=8 speculative decoding
python3 rdk_chat.py --bucket s1                # Decode-optimized ~10.2 tok/s
```

---

## Supported & Upcoming BPU Models

This repository is organized under `models/` to host multiple ready-to-run RDK X3 BPU models:

| Model | Path | Status | BPU Runtime Highlight |
|---|---|---|---|
| **`Qwen/Qwen2.5-0.5B-Instruct`** | [`models/qwen2.5-0.5b-instruct`](models/qwen2.5-0.5b-instruct/) | **Released (`v1.0.0`)** | 96.7% ARC-Easy ret. • 149 tok/s prefill • 10.2 tok/s decode • 268 MB RSS |
| **`Qwen/Qwen2.5-Coder-0.5B-Instruct`** | *Planned* | Roadmap | Code-specialized 0.5B runtime sharing the same hybrid engine |
| **Compact Vision + LLM / Tiny VLM** | *Planned* | Roadmap | On-BPU OCR/object understanding paired with Qwen2.5-0.5B |

---

## Repository Structure

```text
├── README.md
├── LICENSE                            # Apache 2.0 License
├── NOTICE                             # Qwen2.5 & D-Robotics attribution
├── CHANGELOG.md                       # Engineering milestones & release history
├── benchmarks/                        # Measured FP16 vs. RDK X3 BPU JSON logs
├── diagrams/                          # Architecture diagrams, charts & UI screenshots
└── models/
    └── qwen2.5-0.5b-instruct/
        ├── CMakeLists.txt             # C++17 RDK X3 build config
        ├── src/                       # libdnn + ARM NEON inference engine
        ├── rdk_chat.py                # Standalone offline ChatML terminal client
        ├── rdk_web.py                 # LAN Web Chat UI (HTTP+HTTPS + SQLite)
        ├── download_models.py         # GitHub Release bundle downloader + SHA256 check
        └── setup_and_build.sh         # One-command RDK X3 installer
```

---

## Acknowledgements & Community
- **Base Model:** [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) by Alibaba Cloud (Apache-2.0)
- **Hardware & Runtime SDK:** **@D-Robotics** D-Robotics RDK X3 (`bernoulli2` BPU, `libdnn`)

See [CHANGELOG.md](CHANGELOG.md) for the full milestone history.

---

## License
This project and runtime code are licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for full terms and third-party attributions.

