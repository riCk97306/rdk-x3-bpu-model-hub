#pragma once

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct CpuMlpLayer {
  std::vector<float> gate_scales;
  std::vector<int8_t> gate_q;
  std::vector<float> up_scales;
  std::vector<int8_t> up_q;
  std::vector<float> down_scales;
  std::vector<int8_t> down_q;
};

class CpuMlpBank {
public:
  int hidden_size = 0;
  int inter_size = 0;
  std::unordered_map<int, CpuMlpLayer> layers;

  bool has_layer(int layer_idx) const { return layers.find(layer_idx) != layers.end(); }

  void load(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open CPU MLP weights: " + path);
    char magic[4];
    ifs.read(magic, 4);
    if (std::memcmp(magic, "QMLP", 4) != 0) throw std::runtime_error("Bad magic in CPU MLP weights");
    uint32_t hdr[4];
    ifs.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    if (hdr[0] != 1) throw std::runtime_error("Unsupported QMLP version");
    int count = static_cast<int>(hdr[1]);
    hidden_size = static_cast<int>(hdr[2]);
    inter_size = static_cast<int>(hdr[3]);

    layers.clear();
    for (int idx = 0; idx < count; ++idx) {
      uint32_t lidx = 0;
      ifs.read(reinterpret_cast<char *>(&lidx), sizeof(lidx));
      CpuMlpLayer layer;
      auto read_mat = [&](int out_d, int in_d, std::vector<float> &sc, std::vector<int8_t> &q) {
        sc.resize(out_d);
        q.resize(static_cast<size_t>(out_d) * in_d);
        ifs.read(reinterpret_cast<char *>(sc.data()), static_cast<size_t>(out_d) * sizeof(float));
        ifs.read(reinterpret_cast<char *>(q.data()), static_cast<size_t>(out_d) * in_d);
      };
      read_mat(inter_size, hidden_size, layer.gate_scales, layer.gate_q);
      read_mat(inter_size, hidden_size, layer.up_scales, layer.up_q);
      read_mat(hidden_size, inter_size, layer.down_scales, layer.down_q);
      if (!ifs) throw std::runtime_error("Truncated CPU MLP file: " + path);
      layers[static_cast<int>(lidx)] = std::move(layer);
    }
  }

  static inline int32_t dot_s8_neon(const int8_t *w, const int8_t *x, int n) {
    int32x4_t acc = vdupq_n_s32(0);
    int k = 0;
    for (; k + 31 < n; k += 32) {
      int8x16_t w0 = vld1q_s8(w + k);
      int8x16_t w1 = vld1q_s8(w + k + 16);
      int8x16_t x0 = vld1q_s8(x + k);
      int8x16_t x1 = vld1q_s8(x + k + 16);
      int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)),
                              vget_high_s8(w0), vget_high_s8(x0));
      int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(x1)),
                              vget_high_s8(w1), vget_high_s8(x1));
      acc = vpadalq_s16(acc, p0);
      acc = vpadalq_s16(acc, p1);
    }
    int32_t s = vaddvq_s32(acc);
    for (; k < n; ++k) s += static_cast<int32_t>(w[k]) * static_cast<int32_t>(x[k]);
    return s;
  }

  static void quantize_rows(const float *x, int rows, int cols,
                            std::vector<float> &scales, std::vector<int8_t> &xq) {
    scales.resize(rows);
    xq.resize(static_cast<size_t>(rows) * cols);
    for (int t = 0; t < rows; ++t) {
      const float *row = &x[static_cast<size_t>(t) * cols];
      float amax = 0.0f;
      for (int c = 0; c < cols; ++c) {
        float v = std::fabs(row[c]);
        if (v > amax) amax = v;
      }
      float s = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
      scales[t] = s;
      float inv_s = 1.0f / s;
      int8_t *dst = &xq[static_cast<size_t>(t) * cols];
      for (int c = 0; c < cols; ++c) {
        int q = static_cast<int>(std::lrintf(row[c] * inv_s));
        dst[c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
    }
  }

  void forward_add(int layer_idx, const float *res_nchw, const float *norm_w,
                   float eps, int valid_len, int s_pad, float *hidden_nchw) const {
    const CpuMlpLayer &L = layers.at(layer_idx);
    const int H = hidden_size;
    const int I = inter_size;

    // RMSNorm from hidden_nchw[c * s_pad + t] directly into token-major xn[t * H + c]
    std::vector<float> xn(static_cast<size_t>(valid_len) * H);
    for (int t = 0; t < valid_len; ++t) {
      float ss = 0.0f;
      for (int c = 0; c < H; ++c) {
        float v = hidden_nchw[c * s_pad + t];
        ss += v * v;
      }
      float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
      float *dst = &xn[static_cast<size_t>(t) * H];
      for (int c = 0; c < H; ++c) {
        dst[c] = hidden_nchw[c * s_pad + t] * inv * norm_w[c];
      }
    }

    std::vector<float> x_scales;
    std::vector<int8_t> x_q;
    quantize_rows(xn.data(), valid_len, H, x_scales, x_q);

    std::vector<float> act(static_cast<size_t>(valid_len) * I);
    for (int t0 = 0; t0 < valid_len; t0 += 4) {
      int nt = std::min(4, valid_len - t0);
#pragma omp parallel for schedule(static)
      for (int j = 0; j < I; ++j) {
        const int8_t *wg = &L.gate_q[static_cast<size_t>(j) * H];
        const int8_t *wu = &L.up_q[static_cast<size_t>(j) * H];
        float sg = L.gate_scales[j];
        float su = L.up_scales[j];
        int32x4_t acc_g[4], acc_u[4];
        for (int b = 0; b < nt; ++b) {
          acc_g[b] = vdupq_n_s32(0);
          acc_u[b] = vdupq_n_s32(0);
        }
        for (int k = 0; k < H; k += 32) {
          int8x16_t g0 = vld1q_s8(wg + k), g1 = vld1q_s8(wg + k + 16);
          int8x16_t u0 = vld1q_s8(wu + k), u1 = vld1q_s8(wu + k + 16);
          for (int b = 0; b < nt; ++b) {
            const int8_t *xp = &x_q[static_cast<size_t>(t0 + b) * H + k];
            int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16);
            int16x8_t pg0 = vmlal_s8(vmull_s8(vget_low_s8(g0), vget_low_s8(x0)), vget_high_s8(g0), vget_high_s8(x0));
            int16x8_t pg1 = vmlal_s8(vmull_s8(vget_low_s8(g1), vget_low_s8(x1)), vget_high_s8(g1), vget_high_s8(x1));
            acc_g[b] = vpadalq_s16(acc_g[b], pg0);
            acc_g[b] = vpadalq_s16(acc_g[b], pg1);

            int16x8_t pu0 = vmlal_s8(vmull_s8(vget_low_s8(u0), vget_low_s8(x0)), vget_high_s8(u0), vget_high_s8(x0));
            int16x8_t pu1 = vmlal_s8(vmull_s8(vget_low_s8(u1), vget_low_s8(x1)), vget_high_s8(u1), vget_high_s8(x1));
            acc_u[b] = vpadalq_s16(acc_u[b], pu0);
            acc_u[b] = vpadalq_s16(acc_u[b], pu1);
          }
        }
        for (int b = 0; b < nt; ++b) {
          float g_val = static_cast<float>(vaddvq_s32(acc_g[b])) * (sg * x_scales[t0 + b]);
          float u_val = static_cast<float>(vaddvq_s32(acc_u[b])) * (su * x_scales[t0 + b]);
          float silu_g = g_val / (1.0f + std::exp(-g_val));
          act[static_cast<size_t>(t0 + b) * I + j] = silu_g * u_val;
        }
      }
    }

    std::vector<float> a_scales;
    std::vector<int8_t> a_q;
    quantize_rows(act.data(), valid_len, I, a_scales, a_q);

    for (int t0 = 0; t0 < valid_len; t0 += 4) {
      int nt = std::min(4, valid_len - t0);
#pragma omp parallel for schedule(static)
      for (int c = 0; c < H; ++c) {
        const int8_t *wd = &L.down_q[static_cast<size_t>(c) * I];
        float sd = L.down_scales[c];
        int32x4_t acc_d[4];
        for (int b = 0; b < nt; ++b) acc_d[b] = vdupq_n_s32(0);
        for (int k = 0; k < I; k += 32) {
          int8x16_t w0 = vld1q_s8(wd + k), w1 = vld1q_s8(wd + k + 16);
          for (int b = 0; b < nt; ++b) {
            const int8_t *ap = &a_q[static_cast<size_t>(t0 + b) * I + k];
            int8x16_t a0 = vld1q_s8(ap), a1 = vld1q_s8(ap + 16);
            int16x8_t pd0 = vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(a0)), vget_high_s8(w0), vget_high_s8(a0));
            int16x8_t pd1 = vmlal_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(a1)), vget_high_s8(w1), vget_high_s8(a1));
            acc_d[b] = vpadalq_s16(acc_d[b], pd0);
            acc_d[b] = vpadalq_s16(acc_d[b], pd1);
          }
        }
        for (int b = 0; b < nt; ++b) {
          float d_val = static_cast<float>(vaddvq_s32(acc_d[b])) * (sd * a_scales[t0 + b]);
          hidden_nchw[c * s_pad + (t0 + b)] = res_nchw[c * s_pad + (t0 + b)] + d_val;
        }
      }
    }
  }
};

