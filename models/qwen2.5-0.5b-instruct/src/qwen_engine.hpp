#pragma once

#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "bpu_runner.hpp"
#include "cpu_mlp.hpp"

struct TimingStats {
  double bpu_qkv_ms = 0.0;
  double bpu_oproj_ms = 0.0;
  double bpu_mlp_ms = 0.0;
  double cpu_mlp_ms = 0.0;
  double cpu_norm_res_ms = 0.0;
  double cpu_attn_ms = 0.0;
  double cpu_lmhead_ms = 0.0;
};

struct QwenConfig {
  int32_t hidden_size = 896;
  int32_t num_layers = 24;
  int32_t num_heads = 14;
  int32_t num_kv_heads = 2;
  int32_t head_dim = 64;
  int32_t vocab_size = 151936;
  float rope_theta = 1000000.0f;
  float rms_norm_eps = 1e-6f;
};

class QwenRdkEngine {
 public:
  QwenConfig cfg;
  int max_ctx = 2048;
  int n_blocks = 28;  // 896 / 32

  // CPU weights
  int32_t embed_quant_version = 1;  // 1=Q8_0, 2=Q4_0
  std::vector<std::vector<float>> in_norm;    // [L][H]
  std::vector<std::vector<float>> post_norm;  // [L][H]
  std::vector<float> final_norm;              // [H]
  std::vector<float> embed_scales;            // [V * 28]
  std::vector<int8_t> embed_qs;               // [V * 896] for Q8_0
  std::vector<uint8_t> embed_q4;              // [V * 448] for Q4_0 split-16 packed

  // RoPE tables [max_ctx * head_dim]
  std::vector<float> cos_table;
  std::vector<float> sin_table;

  // KV Cache: [L][num_kv_heads][max_ctx * head_dim]
  std::vector<std::vector<float>> k_cache;
  std::vector<std::vector<float>> v_cache;
  int past_len = 0;

  // BPU slots for S=1 and optional S=64, S=8
  std::vector<std::unique_ptr<BpuModelSlot>> qkv_s1, oproj_s1, mlp_s1;
  std::vector<std::unique_ptr<BpuModelSlot>> qkv_s64, oproj_s64, mlp_s64;
  std::vector<std::unique_ptr<BpuModelSlot>> qkv_s8, oproj_s8, mlp_s8;
  bool has_s64 = false;
  bool has_s8 = false;
  CpuMlpBank cpu_mlps;

  void load_cpu_mlps(const std::string &path) {
    if (!path.empty()) cpu_mlps.load(path);
  }

  // Scratch buffers
  std::vector<float> hidden_buf;   // [H * 64]
  std::vector<float> res_buf;      // [H * 64]
  std::vector<float> final_h;      // [H]
  std::vector<float> logits_buf;   // [V]

  static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  void load_cpu_weights(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open CPU weights: " + path);

    char magic[4];
    ifs.read(magic, 4);
    if (std::memcmp(magic, "QRDK", 4) != 0) throw std::runtime_error("Bad magic in CPU weights");

    int32_t hdr_i[7];
    float hdr_f[2];
    ifs.read(reinterpret_cast<char *>(hdr_i), sizeof(hdr_i));
    ifs.read(reinterpret_cast<char *>(hdr_f), sizeof(hdr_f));

    embed_quant_version = hdr_i[0];
    cfg.hidden_size = hdr_i[1];
    cfg.num_layers = hdr_i[2];
    cfg.num_heads = hdr_i[3];
    cfg.num_kv_heads = hdr_i[4];
    cfg.head_dim = hdr_i[5];
    cfg.vocab_size = hdr_i[6];
    cfg.rope_theta = hdr_f[0];
    cfg.rms_norm_eps = hdr_f[1];
    n_blocks = cfg.hidden_size / 32;

    in_norm.resize(cfg.num_layers, std::vector<float>(cfg.hidden_size));
    post_norm.resize(cfg.num_layers, std::vector<float>(cfg.hidden_size));
    for (int i = 0; i < cfg.num_layers; ++i) {
      ifs.read(reinterpret_cast<char *>(in_norm[i].data()), cfg.hidden_size * sizeof(float));
      ifs.read(reinterpret_cast<char *>(post_norm[i].data()), cfg.hidden_size * sizeof(float));
    }
    final_norm.resize(cfg.hidden_size);
    ifs.read(reinterpret_cast<char *>(final_norm.data()), cfg.hidden_size * sizeof(float));

    if (embed_quant_version == 3) {
      embed_scales.resize(static_cast<size_t>(cfg.vocab_size));
      embed_qs.resize(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size);
      ifs.read(reinterpret_cast<char *>(embed_scales.data()), embed_scales.size() * sizeof(float));
      ifs.read(reinterpret_cast<char *>(embed_qs.data()), embed_qs.size() * sizeof(int8_t));
    } else if (embed_quant_version == 2) {
      embed_scales.resize(static_cast<size_t>(cfg.vocab_size) * n_blocks);
      embed_q4.resize(static_cast<size_t>(cfg.vocab_size) * (cfg.hidden_size / 2));
      ifs.read(reinterpret_cast<char *>(embed_scales.data()), embed_scales.size() * sizeof(float));
      ifs.read(reinterpret_cast<char *>(embed_q4.data()), embed_q4.size() * sizeof(uint8_t));
    } else if (embed_quant_version == 1) {
      embed_scales.resize(static_cast<size_t>(cfg.vocab_size) * n_blocks);
      embed_qs.resize(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size);
      ifs.read(reinterpret_cast<char *>(embed_scales.data()), embed_scales.size() * sizeof(float));
      ifs.read(reinterpret_cast<char *>(embed_qs.data()), embed_qs.size() * sizeof(int8_t));
    } else {
      throw std::runtime_error("Unsupported embed_quant_version");
    }
    if (!ifs) throw std::runtime_error("Truncated CPU weights file");

    // Precompute RoPE
    cos_table.resize(max_ctx * cfg.head_dim);
    sin_table.resize(max_ctx * cfg.head_dim);
    for (int pos = 0; pos < max_ctx; ++pos) {
      for (int d = 0; d < cfg.head_dim / 2; ++d) {
        double freq = 1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                                     static_cast<double>(2 * d) / cfg.head_dim);
        double ang = pos * freq;
        float c = static_cast<float>(std::cos(ang));
        float s = static_cast<float>(std::sin(ang));
        cos_table[pos * cfg.head_dim + d] = c;
        cos_table[pos * cfg.head_dim + d + cfg.head_dim / 2] = c;
        sin_table[pos * cfg.head_dim + d] = s;
        sin_table[pos * cfg.head_dim + d + cfg.head_dim / 2] = s;
      }
    }

    k_cache.resize(cfg.num_layers);
    v_cache.resize(cfg.num_layers);
    size_t kv_elems = static_cast<size_t>(cfg.num_kv_heads) * max_ctx * cfg.head_dim;
    for (int i = 0; i < cfg.num_layers; ++i) {
      k_cache[i].assign(kv_elems, 0.0f);
      v_cache[i].assign(kv_elems, 0.0f);
    }

    hidden_buf.resize(cfg.hidden_size * 64);
    res_buf.resize(cfg.hidden_size * 64);
    final_h.resize(cfg.hidden_size);
    logits_buf.resize(cfg.vocab_size);
  }

  void load_bpu_dir(const std::string &bin_dir, bool load_s1 = true, bool load_s64 = true, bool load_s8 = false) {
    auto load_bucket = [&](int s,
                           std::vector<std::unique_ptr<BpuModelSlot>> &qv,
                           std::vector<std::unique_ptr<BpuModelSlot>> &ov,
                           std::vector<std::unique_ptr<BpuModelSlot>> &mv) {
      qv.resize(cfg.num_layers);
      ov.resize(cfg.num_layers);
      mv.resize(cfg.num_layers);
      for (int i = 0; i < cfg.num_layers; ++i) {
        char buf[512];
        qv[i] = std::make_unique<BpuModelSlot>();
        ov[i] = std::make_unique<BpuModelSlot>();
        std::snprintf(buf, sizeof(buf), "%s/s%d/layer_%02d_qkv_s%d.bin", bin_dir.c_str(), s, i, s);
        qv[i]->load(buf);
        std::snprintf(buf, sizeof(buf), "%s/s%d/layer_%02d_oproj_s%d.bin", bin_dir.c_str(), s, i, s);
        ov[i]->load(buf);
        if (!cpu_mlps.has_layer(i)) {
          mv[i] = std::make_unique<BpuModelSlot>();
          std::snprintf(buf, sizeof(buf), "%s/s%d/layer_%02d_mlp_s%d.bin", bin_dir.c_str(), s, i, s);
          mv[i]->load(buf);
        }
      }
    };

    if (load_s1) {
      load_bucket(1, qkv_s1, oproj_s1, mlp_s1);
    }
    if (load_s64) {
      load_bucket(64, qkv_s64, oproj_s64, mlp_s64);
      has_s64 = true;
    }
    if (load_s8) {
      load_bucket(8, qkv_s8, oproj_s8, mlp_s8);
      has_s8 = true;
    }
  }

  void reset_kv() { past_len = 0; }

  void embed_token_vec(int32_t tok, float *dst_unit) const {
    if (embed_quant_version == 3) {
      float s = embed_scales[tok];
      const int8_t *qs = &embed_qs[static_cast<size_t>(tok) * cfg.hidden_size];
      for (int c = 0; c < cfg.hidden_size; ++c) {
        dst_unit[c] = static_cast<float>(qs[c]) * s;
      }
      return;
    }
    const float *sc = &embed_scales[static_cast<size_t>(tok) * n_blocks];
    if (embed_quant_version == 2) {
      const uint8_t *qp = &embed_q4[static_cast<size_t>(tok) * (cfg.hidden_size / 2)];
      for (int b = 0; b < n_blocks; ++b) {
        float s = sc[b];
        const uint8_t *bp = qp + b * 16;
        for (int j = 0; j < 16; ++j) {
          uint8_t byte = bp[j];
          int8_t q0 = static_cast<int8_t>(byte & 0x0F) - 8;
          int8_t q1 = static_cast<int8_t>(byte >> 4) - 8;
          dst_unit[b * 32 + j] = static_cast<float>(q0) * s;
          dst_unit[b * 32 + j + 16] = static_cast<float>(q1) * s;
        }
      }
    } else {
      const int8_t *qs = &embed_qs[static_cast<size_t>(tok) * cfg.hidden_size];
      for (int b = 0; b < n_blocks; ++b) {
        float s = sc[b];
        for (int j = 0; j < 32; ++j) {
          dst_unit[b * 32 + j] = static_cast<float>(qs[b * 32 + j]) * s;
        }
      }
    }
  }

  void embed_lookup_nchw(const int32_t *tokens, int valid_len, int s_pad, float *dst) const {
    if (s_pad == 1) {
      embed_token_vec(tokens[0], dst);
      return;
    }
    std::memset(dst, 0, static_cast<size_t>(cfg.hidden_size) * s_pad * sizeof(float));
    std::vector<float> tmp(cfg.hidden_size);
    for (int t = 0; t < valid_len; ++t) {
      embed_token_vec(tokens[t], tmp.data());
      for (int c = 0; c < cfg.hidden_size; ++c) {
        dst[c * s_pad + t] = tmp[c];
      }
    }
  }

  void rmsnorm_nchw(const float *x, const float *w, int valid_len, int s_pad, float *out) const {
    const int H = cfg.hidden_size;
    if (s_pad == 1) {
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (int c = 0; c < H; c += 4) {
        float32x4_t vx = vld1q_f32(x + c);
        acc = vfmaq_f32(acc, vx, vx);
      }
      float sum_sq = vaddvq_f32(acc);
      float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + cfg.rms_norm_eps);
      float32x4_t vinv = vdupq_n_f32(inv_rms);
      for (int c = 0; c < H; c += 4) {
        float32x4_t vx = vld1q_f32(x + c);
        float32x4_t vw = vld1q_f32(w + c);
        vst1q_f32(out + c, vmulq_f32(vmulq_f32(vx, vinv), vw));
      }
      return;
    }

    // Cache-friendly channel-outer pass with NEON along sequence dimension t
    float inv_rms[64];
    float sum_sq[64];
    std::memset(sum_sq, 0, valid_len * sizeof(float));
    int t4_end = (valid_len / 4) * 4;
    for (int c = 0; c < H; ++c) {
      const float *xc = x + c * s_pad;
      for (int t = 0; t < t4_end; t += 4) {
        float32x4_t vx = vld1q_f32(xc + t);
        float32x4_t vs = vld1q_f32(sum_sq + t);
        vst1q_f32(sum_sq + t, vfmaq_f32(vs, vx, vx));
      }
      for (int t = t4_end; t < valid_len; ++t) {
        sum_sq[t] += xc[t] * xc[t];
      }
    }
    for (int t = 0; t < valid_len; ++t) {
      inv_rms[t] = 1.0f / std::sqrt(sum_sq[t] / static_cast<float>(H) + cfg.rms_norm_eps);
    }
    for (int c = 0; c < H; ++c) {
      const float *xc = x + c * s_pad;
      float *oc = out + c * s_pad;
      float wc = w[c];
      float32x4_t vwc = vdupq_n_f32(wc);
      for (int t = 0; t < t4_end; t += 4) {
        float32x4_t vx = vld1q_f32(xc + t);
        float32x4_t vi = vld1q_f32(inv_rms + t);
        vst1q_f32(oc + t, vmulq_f32(vmulq_f32(vx, vi), vwc));
      }
      for (int t = t4_end; t < valid_len; ++t) {
        oc[t] = xc[t] * inv_rms[t] * wc;
      }
      if (valid_len < s_pad) {
        std::memset(oc + valid_len, 0, (s_pad - valid_len) * sizeof(float));
      }
    }
  }

  static inline float32x4_t vexpq_f32_fast(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.336544f));
    x = vminq_f32(x, vdupq_n_f32(88.722839f));
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
    r = vfmsq_f32(r, fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t y = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), r2, p);
    int32x4_t n = vcvtq_s32_f32(fx);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(pow2n));
  }

  void cpu_attention(int layer, const float *qkv, int valid_len, int s_pad, float *attn_out) {
    const int nH = cfg.num_heads;
    const int nKV = cfg.num_kv_heads;
    const int D = cfg.head_dim;
    const int q_dim = nH * D;
    const int kv_dim = nKV * D;
    const int n_rep = nH / nKV;
    const int d2 = D / 2;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    if (past_len + valid_len > max_ctx) {
      throw std::runtime_error("Exceeded max_ctx in KV cache");
    }

    // 1. Write RoPE-rotated K and raw V into cache
    for (int t = 0; t < valid_len; ++t) {
      int pos = past_len + t;
      const float *cos_p = &cos_table[pos * D];
      const float *sin_p = &sin_table[pos * D];
      for (int kvh = 0; kvh < nKV; ++kvh) {
        float *kc = &k_cache[layer][(static_cast<size_t>(kvh) * max_ctx + pos) * D];
        float *vc = &v_cache[layer][(static_cast<size_t>(kvh) * max_ctx + pos) * D];
        for (int d = 0; d < d2; ++d) {
          float k0 = qkv[(q_dim + kvh * D + d) * s_pad + t];
          float k1 = qkv[(q_dim + kvh * D + d + d2) * s_pad + t];
          kc[d] = k0 * cos_p[d] - k1 * sin_p[d];
          kc[d + d2] = k1 * cos_p[d] + k0 * sin_p[d];
          vc[d] = qkv[(q_dim + kv_dim + kvh * D + d) * s_pad + t];
          vc[d + d2] = qkv[(q_dim + kv_dim + kvh * D + d + d2) * s_pad + t];
        }
      }
    }

    if (s_pad > 1) {
      std::memset(attn_out, 0, static_cast<size_t>(q_dim) * s_pad * sizeof(float));
    }

    // 2. Causal GQA attention across heads (zero heap allocs, 4-way K unroll, NEON vexpq, register acc_v)
#pragma omp parallel for schedule(static)
    for (int h = 0; h < nH; ++h) {
      int kvh = h / n_rep;
      const float *k_base = &k_cache[layer][static_cast<size_t>(kvh) * max_ctx * D];
      const float *v_base = &v_cache[layer][static_cast<size_t>(kvh) * max_ctx * D];
      alignas(16) float q_rot[64];
      alignas(16) float probs[2048];
      const float32x4_t v_inv_d = vdupq_n_f32(inv_sqrt_d);

      for (int t = 0; t < valid_len; ++t) {
        int pos = past_len + t;
        int total_k = pos + 1;
        const float *cos_p = &cos_table[pos * D];
        const float *sin_p = &sin_table[pos * D];

        for (int d = 0; d < d2; ++d) {
          float q0 = qkv[(h * D + d) * s_pad + t];
          float q1 = qkv[(h * D + d + d2) * s_pad + t];
          q_rot[d] = q0 * cos_p[d] - q1 * sin_p[d];
          q_rot[d + d2] = q1 * cos_p[d] + q0 * sin_p[d];
        }

        // Keep query vector resident in 16 NEON registers during Q*K scan when D == 64
        float32x4_t vmax_s = vdupq_n_f32(-1e30f);
        float max_s = -1e30f;
        int kp = 0;
        if (D == 64) {
          float32x4_t qr0 = vld1q_f32(q_rot + 0), qr1 = vld1q_f32(q_rot + 4);
          float32x4_t qr2 = vld1q_f32(q_rot + 8), qr3 = vld1q_f32(q_rot + 12);
          float32x4_t qr4 = vld1q_f32(q_rot + 16), qr5 = vld1q_f32(q_rot + 20);
          float32x4_t qr6 = vld1q_f32(q_rot + 24), qr7 = vld1q_f32(q_rot + 28);
          float32x4_t qr8 = vld1q_f32(q_rot + 32), qr9 = vld1q_f32(q_rot + 36);
          float32x4_t qr10 = vld1q_f32(q_rot + 40), qr11 = vld1q_f32(q_rot + 44);
          float32x4_t qr12 = vld1q_f32(q_rot + 48), qr13 = vld1q_f32(q_rot + 52);
          float32x4_t qr14 = vld1q_f32(q_rot + 56), qr15 = vld1q_f32(q_rot + 60);

          for (; kp + 3 < total_k; kp += 4) {
            const float *k0 = k_base + kp * 64;
            const float *k1 = k0 + 64;
            const float *k2 = k0 + 128;
            const float *k3 = k0 + 192;
            __builtin_prefetch(k0 + 512, 0, 0);

            float32x4_t d0 = vmulq_f32(qr0, vld1q_f32(k0 + 0));
            float32x4_t d1 = vmulq_f32(qr0, vld1q_f32(k1 + 0));
            float32x4_t d2v = vmulq_f32(qr0, vld1q_f32(k2 + 0));
            float32x4_t d3 = vmulq_f32(qr0, vld1q_f32(k3 + 0));

            d0 = vfmaq_f32(d0, qr1, vld1q_f32(k0 + 4));   d1 = vfmaq_f32(d1, qr1, vld1q_f32(k1 + 4));
            d2v = vfmaq_f32(d2v, qr1, vld1q_f32(k2 + 4)); d3 = vfmaq_f32(d3, qr1, vld1q_f32(k3 + 4));
            d0 = vfmaq_f32(d0, qr2, vld1q_f32(k0 + 8));   d1 = vfmaq_f32(d1, qr2, vld1q_f32(k1 + 8));
            d2v = vfmaq_f32(d2v, qr2, vld1q_f32(k2 + 8)); d3 = vfmaq_f32(d3, qr2, vld1q_f32(k3 + 8));
            d0 = vfmaq_f32(d0, qr3, vld1q_f32(k0 + 12));  d1 = vfmaq_f32(d1, qr3, vld1q_f32(k1 + 12));
            d2v = vfmaq_f32(d2v, qr3, vld1q_f32(k2 + 12));d3 = vfmaq_f32(d3, qr3, vld1q_f32(k3 + 12));
            d0 = vfmaq_f32(d0, qr4, vld1q_f32(k0 + 16));  d1 = vfmaq_f32(d1, qr4, vld1q_f32(k1 + 16));
            d2v = vfmaq_f32(d2v, qr4, vld1q_f32(k2 + 16));d3 = vfmaq_f32(d3, qr4, vld1q_f32(k3 + 16));
            d0 = vfmaq_f32(d0, qr5, vld1q_f32(k0 + 20));  d1 = vfmaq_f32(d1, qr5, vld1q_f32(k1 + 20));
            d2v = vfmaq_f32(d2v, qr5, vld1q_f32(k2 + 20));d3 = vfmaq_f32(d3, qr5, vld1q_f32(k3 + 20));
            d0 = vfmaq_f32(d0, qr6, vld1q_f32(k0 + 24));  d1 = vfmaq_f32(d1, qr6, vld1q_f32(k1 + 24));
            d2v = vfmaq_f32(d2v, qr6, vld1q_f32(k2 + 24));d3 = vfmaq_f32(d3, qr6, vld1q_f32(k3 + 24));
            d0 = vfmaq_f32(d0, qr7, vld1q_f32(k0 + 28));  d1 = vfmaq_f32(d1, qr7, vld1q_f32(k1 + 28));
            d2v = vfmaq_f32(d2v, qr7, vld1q_f32(k2 + 28));d3 = vfmaq_f32(d3, qr7, vld1q_f32(k3 + 28));
            d0 = vfmaq_f32(d0, qr8, vld1q_f32(k0 + 32));  d1 = vfmaq_f32(d1, qr8, vld1q_f32(k1 + 32));
            d2v = vfmaq_f32(d2v, qr8, vld1q_f32(k2 + 32));d3 = vfmaq_f32(d3, qr8, vld1q_f32(k3 + 32));
            d0 = vfmaq_f32(d0, qr9, vld1q_f32(k0 + 36));  d1 = vfmaq_f32(d1, qr9, vld1q_f32(k1 + 36));
            d2v = vfmaq_f32(d2v, qr9, vld1q_f32(k2 + 36));d3 = vfmaq_f32(d3, qr9, vld1q_f32(k3 + 36));
            d0 = vfmaq_f32(d0, qr10, vld1q_f32(k0 + 40)); d1 = vfmaq_f32(d1, qr10, vld1q_f32(k1 + 40));
            d2v = vfmaq_f32(d2v, qr10, vld1q_f32(k2 + 40));d3 = vfmaq_f32(d3, qr10, vld1q_f32(k3 + 40));
            d0 = vfmaq_f32(d0, qr11, vld1q_f32(k0 + 44)); d1 = vfmaq_f32(d1, qr11, vld1q_f32(k1 + 44));
            d2v = vfmaq_f32(d2v, qr11, vld1q_f32(k2 + 44));d3 = vfmaq_f32(d3, qr11, vld1q_f32(k3 + 44));
            d0 = vfmaq_f32(d0, qr12, vld1q_f32(k0 + 48)); d1 = vfmaq_f32(d1, qr12, vld1q_f32(k1 + 48));
            d2v = vfmaq_f32(d2v, qr12, vld1q_f32(k2 + 48));d3 = vfmaq_f32(d3, qr12, vld1q_f32(k3 + 48));
            d0 = vfmaq_f32(d0, qr13, vld1q_f32(k0 + 52)); d1 = vfmaq_f32(d1, qr13, vld1q_f32(k1 + 52));
            d2v = vfmaq_f32(d2v, qr13, vld1q_f32(k2 + 52));d3 = vfmaq_f32(d3, qr13, vld1q_f32(k3 + 52));
            d0 = vfmaq_f32(d0, qr14, vld1q_f32(k0 + 56)); d1 = vfmaq_f32(d1, qr14, vld1q_f32(k1 + 56));
            d2v = vfmaq_f32(d2v, qr14, vld1q_f32(k2 + 56));d3 = vfmaq_f32(d3, qr14, vld1q_f32(k3 + 56));
            d0 = vfmaq_f32(d0, qr15, vld1q_f32(k0 + 60)); d1 = vfmaq_f32(d1, qr15, vld1q_f32(k1 + 60));
            d2v = vfmaq_f32(d2v, qr15, vld1q_f32(k2 + 60));d3 = vfmaq_f32(d3, qr15, vld1q_f32(k3 + 60));

            float32x4_t sc4 = vmulq_f32(vpaddq_f32(vpaddq_f32(d0, d1), vpaddq_f32(d2v, d3)), v_inv_d);
            vst1q_f32(probs + kp, sc4);
            vmax_s = vmaxq_f32(vmax_s, sc4);
          }
          max_s = vmaxvq_f32(vmax_s);
        }
        for (; kp < total_k; ++kp) {
          const float *kp_ptr = k_base + kp * D;
          float32x4_t dot = vdupq_n_f32(0.0f);
          for (int d = 0; d < D; d += 4) {
            dot = vfmaq_f32(dot, vld1q_f32(q_rot + d), vld1q_f32(kp_ptr + d));
          }
          float sc = vaddvq_f32(dot) * inv_sqrt_d;
          probs[kp] = sc;
          if (sc > max_s) max_s = sc;
        }

        // Vectorized NEON exp(probs - max_s)
        float32x4_t vmax_bc = vdupq_n_f32(max_s);
        float32x4_t vsum_e = vdupq_n_f32(0.0f);
        kp = 0;
        for (; kp + 3 < total_k; kp += 4) {
          float32x4_t e = vexpq_f32_fast(vsubq_f32(vld1q_f32(probs + kp), vmax_bc));
          vst1q_f32(probs + kp, e);
          vsum_e = vaddq_f32(vsum_e, e);
        }
        float sum_e = vaddvq_f32(vsum_e);
        for (; kp < total_k; ++kp) {
          float e = std::exp(probs[kp] - max_s);
          probs[kp] = e;
          sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;

        if (D == 64) {
          float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
          float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f), a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
          float32x4_t a8 = vdupq_n_f32(0.0f), a9 = vdupq_n_f32(0.0f), a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
          float32x4_t a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f), a14 = vdupq_n_f32(0.0f), a15 = vdupq_n_f32(0.0f);
          for (int vk = 0; vk < total_k; ++vk) {
            float32x4_t vp = vdupq_n_f32(probs[vk] * inv_sum);
            const float *vp_ptr = v_base + vk * 64;
            if ((vk & 3) == 0) __builtin_prefetch(vp_ptr + 512, 0, 0);
            a0 = vfmaq_f32(a0, vp, vld1q_f32(vp_ptr + 0));
            a1 = vfmaq_f32(a1, vp, vld1q_f32(vp_ptr + 4));
            a2 = vfmaq_f32(a2, vp, vld1q_f32(vp_ptr + 8));
            a3 = vfmaq_f32(a3, vp, vld1q_f32(vp_ptr + 12));
            a4 = vfmaq_f32(a4, vp, vld1q_f32(vp_ptr + 16));
            a5 = vfmaq_f32(a5, vp, vld1q_f32(vp_ptr + 20));
            a6 = vfmaq_f32(a6, vp, vld1q_f32(vp_ptr + 24));
            a7 = vfmaq_f32(a7, vp, vld1q_f32(vp_ptr + 28));
            a8 = vfmaq_f32(a8, vp, vld1q_f32(vp_ptr + 32));
            a9 = vfmaq_f32(a9, vp, vld1q_f32(vp_ptr + 36));
            a10 = vfmaq_f32(a10, vp, vld1q_f32(vp_ptr + 40));
            a11 = vfmaq_f32(a11, vp, vld1q_f32(vp_ptr + 44));
            a12 = vfmaq_f32(a12, vp, vld1q_f32(vp_ptr + 48));
            a13 = vfmaq_f32(a13, vp, vld1q_f32(vp_ptr + 52));
            a14 = vfmaq_f32(a14, vp, vld1q_f32(vp_ptr + 56));
            a15 = vfmaq_f32(a15, vp, vld1q_f32(vp_ptr + 60));
          }
          alignas(16) float acc_tmp[64];
          vst1q_f32(acc_tmp + 0, a0);   vst1q_f32(acc_tmp + 4, a1);
          vst1q_f32(acc_tmp + 8, a2);   vst1q_f32(acc_tmp + 12, a3);
          vst1q_f32(acc_tmp + 16, a4);  vst1q_f32(acc_tmp + 20, a5);
          vst1q_f32(acc_tmp + 24, a6);  vst1q_f32(acc_tmp + 28, a7);
          vst1q_f32(acc_tmp + 32, a8);  vst1q_f32(acc_tmp + 36, a9);
          vst1q_f32(acc_tmp + 40, a10); vst1q_f32(acc_tmp + 44, a11);
          vst1q_f32(acc_tmp + 48, a12); vst1q_f32(acc_tmp + 52, a13);
          vst1q_f32(acc_tmp + 56, a14); vst1q_f32(acc_tmp + 60, a15);
          for (int d = 0; d < 64; ++d) {
            attn_out[(h * 64 + d) * s_pad + t] = acc_tmp[d];
          }
        } else {
          float acc_tmp[128] = {0};
          for (int vk = 0; vk < total_k; ++vk) {
            float32x4_t vp = vdupq_n_f32(probs[vk] * inv_sum);
            const float *vp_ptr = v_base + vk * D;
            for (int d = 0; d < D; d += 4) {
              vst1q_f32(acc_tmp + d, vfmaq_f32(vld1q_f32(acc_tmp + d), vp, vld1q_f32(vp_ptr + d)));
            }
          }
          for (int d = 0; d < D; ++d) {
            attn_out[(h * D + d) * s_pad + t] = acc_tmp[d];
          }
        }
      }
    }
  }

  void compute_lm_head_q8_neon(const float *h_f32, float *logits_out) const {
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int NB = n_blocks;

    if (embed_quant_version == 3) {
      float amax = 0.0f;
      for (int c = 0; c < H; ++c) {
        float v = std::fabs(h_f32[c]);
        if (v > amax) amax = v;
      }
      float h_scale = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
      float inv_s = 1.0f / h_scale;
      std::vector<int8_t> h_qs(H);
      for (int c = 0; c < H; ++c) {
        int q = static_cast<int>(std::lrintf(h_f32[c] * inv_s));
        h_qs[c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
      const int8_t *hq_ptr = h_qs.data();
#pragma omp parallel for schedule(static)
      for (int v = 0; v < V; ++v) {
        const int8_t *w_q = &embed_qs[static_cast<size_t>(v) * H];
        int32x4_t acc = vdupq_n_s32(0);
        for (int k = 0; k < H; k += 32) {
          int8x16_t w0 = vld1q_s8(w_q + k), w1 = vld1q_s8(w_q + k + 16);
          int8x16_t h0 = vld1q_s8(hq_ptr + k), h1 = vld1q_s8(hq_ptr + k + 16);
          int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(h0)), vget_high_s8(w0), vget_high_s8(h0));
          int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(h1)), vget_high_s8(w1), vget_high_s8(h1));
          acc = vpadalq_s16(acc, p0);
          acc = vpadalq_s16(acc, p1);
        }
        logits_out[v] = static_cast<float>(vaddvq_s32(acc)) * (embed_scales[v] * h_scale);
      }
      return;
    }

    // Quantize activation h_f32 per block of 32
    std::vector<float> h_scales(NB);
    std::vector<int8_t> h_qs(H);
    for (int b = 0; b < NB; ++b) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        float v = std::fabs(h_f32[b * 32 + j]);
        if (v > amax) amax = v;
      }
      float s = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
      float inv_s = 1.0f / s;
      h_scales[b] = s;
      for (int j = 0; j < 32; ++j) {
        int q = static_cast<int>(std::lrintf(h_f32[b * 32 + j] * inv_s));
        h_qs[b * 32 + j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
    }

    if (embed_quant_version == 2) {
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      const int8x16_t bias_8 = vdupq_n_s8(8);
#pragma omp parallel for schedule(static)
      for (int v = 0; v < V; ++v) {
        const float *w_sc = &embed_scales[static_cast<size_t>(v) * NB];
        const uint8_t *w_p = &embed_q4[static_cast<size_t>(v) * (H / 2)];
        float sum = 0.0f;
        for (int b = 0; b < NB; ++b) {
          uint8x16_t packed = vld1q_u8(w_p + b * 16);
          int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), bias_8);
          int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias_8);
          const int8_t *hq_b = h_qs.data() + b * 32;
          int8x16_t h0 = vld1q_s8(hq_b), h1 = vld1q_s8(hq_b + 16);
          int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(h0)), vget_high_s8(w0), vget_high_s8(h0));
          int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(h1)), vget_high_s8(w1), vget_high_s8(h1));
          sum += static_cast<float>(vaddvq_s32(vpadalq_s16(vpaddlq_s16(p0), p1))) * (w_sc[b] * h_scales[b]);
        }
        logits_out[v] = sum;
      }
      return;
    }

#pragma omp parallel for schedule(static)
    for (int v = 0; v < V; ++v) {
      const float *w_sc = &embed_scales[static_cast<size_t>(v) * NB];
      const int8_t *w_q = &embed_qs[static_cast<size_t>(v) * H];
      float sum = 0.0f;
      for (int b = 0; b < NB; ++b) {
        const int8_t *hq_b = h_qs.data() + b * 32;
        int8x16_t w0 = vld1q_s8(w_q + b * 32), w1 = vld1q_s8(w_q + b * 32 + 16);
        int8x16_t h0 = vld1q_s8(hq_b), h1 = vld1q_s8(hq_b + 16);
        int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(h0)), vget_high_s8(w0), vget_high_s8(h0));
        int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(h1)), vget_high_s8(w1), vget_high_s8(h1));
        sum += static_cast<float>(vaddvq_s32(vpadalq_s16(vpaddlq_s16(p0), p1))) * (w_sc[b] * h_scales[b]);
      }
      logits_out[v] = sum;
    }
  }

  void compute_lm_head_batch_q8row(const float *tmp_norm_nchw, int valid_len, int s_pad, float *logits_mat) const {
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    std::vector<float> h_scales(valid_len);
    std::vector<int8_t> h_qs(static_cast<size_t>(valid_len) * H);
    for (int t = 0; t < valid_len; ++t) {
      float amax = 0.0f;
      for (int c = 0; c < H; ++c) {
        float val = std::fabs(tmp_norm_nchw[c * s_pad + t]);
        if (val > amax) amax = val;
      }
      float hs = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
      float inv_s = 1.0f / hs;
      h_scales[t] = hs;
      int8_t *dst = &h_qs[static_cast<size_t>(t) * H];
      for (int c = 0; c < H; ++c) {
        int q = static_cast<int>(std::lrintf(tmp_norm_nchw[c * s_pad + t] * inv_s));
        dst[c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
    }

    // Tile across up to 4 tokens per pass over embed_qs (fits easily in L1 cache)
    for (int t0 = 0; t0 < valid_len; t0 += 4) {
      int nt = std::min(4, valid_len - t0);
#pragma omp parallel for schedule(static)
      for (int v = 0; v < V; ++v) {
        const int8_t *w_q = &embed_qs[static_cast<size_t>(v) * H];
        float w_sc = embed_scales[v];
        int32x4_t acc[4];
        for (int j = 0; j < nt; ++j) acc[j] = vdupq_n_s32(0);
        for (int k = 0; k < H; k += 32) {
          int8x16_t w0 = vld1q_s8(w_q + k), w1 = vld1q_s8(w_q + k + 16);
          int8x8_t wl0 = vget_low_s8(w0), wh0 = vget_high_s8(w0);
          int8x8_t wl1 = vget_low_s8(w1), wh1 = vget_high_s8(w1);
          for (int j = 0; j < nt; ++j) {
            const int8_t *hq = &h_qs[static_cast<size_t>(t0 + j) * H + k];
            int8x16_t h0 = vld1q_s8(hq), h1 = vld1q_s8(hq + 16);
            int16x8_t p0 = vmlal_s8(vmull_s8(wl0, vget_low_s8(h0)), wh0, vget_high_s8(h0));
            int16x8_t p1 = vmlal_s8(vmull_s8(wl1, vget_low_s8(h1)), wh1, vget_high_s8(h1));
            acc[j] = vpadalq_s16(acc[j], p0);
            acc[j] = vpadalq_s16(acc[j], p1);
          }
        }
        for (int j = 0; j < nt; ++j) {
          logits_mat[static_cast<size_t>(t0 + j) * V + v] =
              static_cast<float>(vaddvq_s32(acc[j])) * (w_sc * h_scales[t0 + j]);
        }
      }
    }
  }

  void forward_chunk(const int32_t *tokens, int valid_len, int s_pad, bool need_logits,
                     TimingStats *stats = nullptr, std::vector<float> *all_logits_out = nullptr) {
    auto &qv = (s_pad == 64) ? qkv_s64 : ((s_pad == 8) ? qkv_s8 : qkv_s1);
    auto &ov = (s_pad == 64) ? oproj_s64 : ((s_pad == 8) ? oproj_s8 : oproj_s1);
    auto &mv = (s_pad == 64) ? mlp_s64 : ((s_pad == 8) ? mlp_s8 : mlp_s1);

    const int H = cfg.hidden_size;
    embed_lookup_nchw(tokens, valid_len, s_pad, hidden_buf.data());

    for (int i = 0; i < cfg.num_layers; ++i) {
      std::memcpy(res_buf.data(), hidden_buf.data(), static_cast<size_t>(H) * s_pad * sizeof(float));

      auto t0 = std::chrono::steady_clock::now();
      rmsnorm_nchw(hidden_buf.data(), in_norm[i].data(), valid_len, s_pad, qv[i]->in_ptr());
      if (stats) stats->cpu_norm_res_ms += ms_since(t0);

      t0 = std::chrono::steady_clock::now();
      qv[i]->infer();
      if (stats) stats->bpu_qkv_ms += ms_since(t0);

      t0 = std::chrono::steady_clock::now();
      cpu_attention(i, qv[i]->out_ptr(), valid_len, s_pad, ov[i]->in_ptr());
      if (stats) stats->cpu_attn_ms += ms_since(t0);

      t0 = std::chrono::steady_clock::now();
      ov[i]->infer();
      if (stats) stats->bpu_oproj_ms += ms_since(t0);

      t0 = std::chrono::steady_clock::now();
      const float *o_out = ov[i]->out_ptr();
      const size_t n_elems = static_cast<size_t>(H) * s_pad;
      for (size_t k = 0; k < n_elems; k += 4) {
        float32x4_t vr = vld1q_f32(res_buf.data() + k);
        float32x4_t vo = vld1q_f32(o_out + k);
        vst1q_f32(hidden_buf.data() + k, vaddq_f32(vr, vo));
      }
      std::memcpy(res_buf.data(), hidden_buf.data(), n_elems * sizeof(float));
      if (cpu_mlps.has_layer(i)) {
        if (stats) stats->cpu_norm_res_ms += ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        cpu_mlps.forward_add(i, res_buf.data(), post_norm[i].data(), cfg.rms_norm_eps, valid_len, s_pad, hidden_buf.data());
        if (stats) stats->cpu_mlp_ms += ms_since(t0);
      } else {
        rmsnorm_nchw(hidden_buf.data(), post_norm[i].data(), valid_len, s_pad, mv[i]->in_ptr());
        if (stats) stats->cpu_norm_res_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        mv[i]->infer();
        if (stats) stats->bpu_mlp_ms += ms_since(t0);

        t0 = std::chrono::steady_clock::now();
        const float *m_out = mv[i]->out_ptr();
        for (size_t k = 0; k < n_elems; k += 4) {
          float32x4_t vr = vld1q_f32(res_buf.data() + k);
          float32x4_t vm = vld1q_f32(m_out + k);
          vst1q_f32(hidden_buf.data() + k, vaddq_f32(vr, vm));
        }
        if (stats) stats->cpu_norm_res_ms += ms_since(t0);
      }
    }

    past_len += valid_len;

    if (need_logits) {
      auto t0 = std::chrono::steady_clock::now();
      // Final RMSNorm for either last token only (logits_buf) or all valid_len tokens (all_logits_out)
      if (all_logits_out != nullptr) {
        all_logits_out->resize(static_cast<size_t>(valid_len) * cfg.vocab_size);
        std::vector<float> tmp_norm(static_cast<size_t>(H) * s_pad);
        rmsnorm_nchw(hidden_buf.data(), final_norm.data(), valid_len, s_pad, tmp_norm.data());
        if (embed_quant_version == 3 && valid_len > 1) {
          compute_lm_head_batch_q8row(tmp_norm.data(), valid_len, s_pad, all_logits_out->data());
        } else {
          for (int t = 0; t < valid_len; ++t) {
            for (int c = 0; c < H; ++c) final_h[c] = tmp_norm[c * s_pad + t];
            compute_lm_head_q8_neon(final_h.data(), &(*all_logits_out)[static_cast<size_t>(t) * cfg.vocab_size]);
          }
        }
      } else {
        int last_t = valid_len - 1;
        for (int c = 0; c < H; ++c) final_h[c] = hidden_buf[c * s_pad + last_t];
        rmsnorm_nchw(final_h.data(), final_norm.data(), 1, 1, res_buf.data());
        compute_lm_head_q8_neon(res_buf.data(), logits_buf.data());
      }
      if (stats) stats->cpu_lmhead_ms += ms_since(t0);
    }
  }

  void prefill_suffix(const int32_t *tokens, int n_tok, TimingStats *stats = nullptr,
                      std::vector<float> *all_logits_out = nullptr) {
    int pos = 0;
    if (all_logits_out) all_logits_out->clear();
    while (pos < n_tok) {
      int rem = n_tok - pos;
      int s_pad = !qkv_s1.empty()
                      ? ((has_s64 && rem >= 6) ? 64 : ((has_s8 && rem >= 4) ? 8 : 1))
                      : (has_s8 ? ((has_s64 && rem >= 16) ? 64 : 8) : 64);
      int chunk = std::min(rem, s_pad);
      bool last = (pos + chunk == n_tok);
      if (all_logits_out != nullptr) {
        std::vector<float> chunk_logits;
        forward_chunk(tokens + pos, chunk, s_pad, true, stats, &chunk_logits);
        all_logits_out->insert(all_logits_out->end(), chunk_logits.begin(), chunk_logits.end());
      } else {
        forward_chunk(tokens + pos, chunk, s_pad, last, stats, nullptr);
      }
      pos += chunk;
    }
  }

  void prefill_tokens(const std::vector<int32_t> &tokens, TimingStats *stats = nullptr,
                      std::vector<float> *all_logits_out = nullptr) {
    reset_kv();
    prefill_suffix(tokens.data(), static_cast<int>(tokens.size()), stats, all_logits_out);
  }

  int32_t argmax_logits() const {
    int32_t best_id = 0;
    float best_v = logits_buf[0];
    for (int32_t v = 1; v < cfg.vocab_size; ++v) {
      if (logits_buf[v] > best_v) {
        best_v = logits_buf[v];
        best_id = v;
      }
    }
    return best_id;
  }
};

