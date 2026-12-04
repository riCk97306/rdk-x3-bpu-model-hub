# Changelog

All notable engineering milestones and releases for the **RDK X3 BPU LLM Runtime** are documented here.

## [v1.0.0] - 2026-12-04

### Added
- **C++17 Hybrid BPU + ARM NEON Inference Engine (`qwen_rdk_engine`):**
  - Zero-copy `libdnn` (`hbDNNInfer`) wrapper (`bpu_runner.hpp`) for static `S=1`, `S=8`, and `S=64` Bernoulli2 BPU `.bin` subgraphs (`72` tiled subgraphs per bucket, `0` unintended CPU fallbacks).
  - Selective ARMv8 NEON `Q8_row` CPU MLP offload (`cpu_mlp.hpp`) for outlier-sensitive early SwiGLU layers (`L02`, `L03`, `L05`), preserving `>= 90%` reasoning accuracy on `S=8`/`S=1` while lowering BPU ION RAM usage.
  - Cache-tiled ARM NEON `Q8_row` tied LM head (`151,936 × 896`, `136.92 MB`) delivering `21.9–22.6 ms/token` decode head latency and `0.999923` FP16 cosine similarity.
  - Optimized ARM NEON `cpu_attention` (`2048`-token context, 4-way K unroll, `vexpq_f32_fast`, zero heap allocations) + incremental prefix KV cache reuse across multi-turn chat (`< 0.5–0.7 s` cached TTFT).
  - Lossless N-gram speculative verification (`--spec-ngram` on `S=8`, up to `13.57 tok/s` on patterned text).
  - Frequency-aware reply repetition penalty (`--rep-penalty 1.15`) + `6`-gram anti-cycle protection + **Adaptive Full Reply** continuation (`--adaptive`, live `NGEN <soft> <hard>` command).
- **Interfaces:**
  - `rdk_chat.py`: Standalone offline ChatML terminal client (pure-Python BPE tokenizer, zero PyTorch/Transformers dependency on RDK X3).
  - `rdk_web.py`: LAN ChatGPT-style responsive Web UI (dual HTTP+HTTPS on port `8080`, local SQLite persistence, instant `S=1`/`S=8`/`S=64` switcher, Speculative toggle, and Adaptive Max Tokens).
- **Verified Benchmarks (RDK X3 Hardware + Original FP16 Reference):**
  - **Full ARC-Easy (2,376 Q):** `57.79%` (`S=64`) vs `59.76%` FP16 (**`96.7%` retention**).
  - **Full ARC-Challenge (1,172 Q):** `30.55%` (`S=64`) vs `33.36%` FP16 (**`91.6%` retention**).
  - **HellaSwag (500 Matched):** `42.80%` (`S=64`) vs `45.40%` FP16 (**`94.3%` retention**).
  - **WikiText-2 PPL (48 chunks):** `26.73` (`S=64`) / `24.57` (`S=8 Hybrid`) vs `18.08` FP16.
  - **Hardware Speed & Memory vs `llama.cpp FP16` on RDK X3:** `149.10 tok/s` prefill (`18.5x`), `429 ms` TTFT (`18.5x`), `8.43–10.23 tok/s` decode (`2.3x–2.8x`), `268–275 MB` Peak RSS (`~5.1x` less RAM).

---

### Pre-Release Engineering History
- **Milestone 1 (`v0.1.0`): Baselines & Constraint Discovery** — Measured PC FP16 & RDK X3 `llama.cpp` (`FP16`, `Q8_0`, `Q4_0`) baselines; identified Bernoulli2 `2048`-channel `Conv2d` limit and `619 MB` BPU ION pool cap.
- **Milestone 2 (`v0.4.0`): Channel Tiling & Quantization Recovery** — Eliminated BPU CPU-fallback nodes via `[2048, 2048, 768]` MLP channel tiling (`72` subgraphs/bucket) and improved naive INT8 ARC-Easy (`300`) from `41.33%` to `54.67%` (`S=64`) using SmoothQuant + per-channel asymmetric calibration.
- **Milestone 3 (`v0.7.0`): Hybrid `S=8`/`S=1` Runtime & NEON Engine** — Built custom C++17 `libdnn` + ARM NEON runtime, isolated `L02/L03/L05` SwiGLU quantization spike to lift `S=8` ARC-Easy (`300`) from `41.0%` to `50.67%`, and optimized `Q8_row` tied LM head + speculative `S=8` verification.
- **Milestone 4 (`v0.9.0`): Long-Context Incremental KV & Web UI** — Extended `max_ctx` to `2048`, implemented incremental prefix KV caching + anti-repetition decoding + dual HTTP/HTTPS ChatGPT-style LAN UI + Adaptive Full Reply mode.

