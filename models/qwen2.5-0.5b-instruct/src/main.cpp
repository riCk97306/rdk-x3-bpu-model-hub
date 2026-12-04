#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "qwen_engine.hpp"

// Minimal JSON integer-array helper for arc_easy_300_tokens.json and chat_prompts_tokens.json
static std::vector<int32_t> parse_int_list(const std::string &s, size_t &pos) {
  std::vector<int32_t> out;
  while (pos < s.size() && s[pos] != '[') ++pos;
  if (pos >= s.size()) return out;
  ++pos;
  while (pos < s.size() && s[pos] != ']') {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == ',' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    if (pos < s.size() && s[pos] == ']') break;
    char *endp = nullptr;
    long val = std::strtol(s.c_str() + pos, &endp, 10);
    out.push_back(static_cast<int32_t>(val));
    pos = static_cast<size_t>(endp - s.c_str());
  }
  if (pos < s.size() && s[pos] == ']') ++pos;
  return out;
}

static int run_arc_eval(QwenRdkEngine &eng, const std::string &arc_json_path) {
  std::ifstream ifs(arc_json_path);
  if (!ifs) {
    std::cerr << "Cannot open " << arc_json_path << "\n";
    return 1;
  }
  std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

  int correct = 0;
  int total = 0;
  size_t pos = 0;
  auto t_start = std::chrono::steady_clock::now();

  while (true) {
    size_t p_key = txt.find("\"prompt_len\":", pos);
    if (p_key == std::string::npos) break;
    pos = p_key + 13;
    int prompt_len = std::atoi(txt.c_str() + pos);

    size_t c_key = txt.find("\"choices_ids\":", pos);
    pos = c_key + 14;
    while (pos < txt.size() && txt[pos] != '[') ++pos;
    ++pos;  // enter outer choices array
    std::vector<std::vector<int32_t>> choices;
    while (pos < txt.size() && txt[pos] != ']') {
      while (pos < txt.size() && txt[pos] != '[' && txt[pos] != ']') ++pos;
      if (txt[pos] == ']') break;
      choices.push_back(parse_int_list(txt, pos));
    }
    size_t g_key = txt.find("\"gold_idx\":", pos);
    pos = g_key + 11;
    int gold_idx = std::atoi(txt.c_str() + pos);

    // Score each choice using common prefix KV cache (exact + 4x faster!)
    int best_idx = 0;
    double best_score = -1e30;
    const int V = eng.cfg.vocab_size;

    int common_len = prompt_len;
    for (size_t ci = 1; ci < choices.size(); ++ci) {
      int k = 0;
      int lim = std::min(common_len, static_cast<int>(choices[ci].size()) - 1);
      while (k < lim && choices[ci][k] == choices[0][k]) ++k;
      common_len = k;
    }
    common_len = std::max(1, common_len);

    // Prefill shared prefix [0 .. common_len - 1] ONCE (only need last token's logits!)
    std::vector<int32_t> prefix_ids(choices[0].begin(), choices[0].begin() + common_len);
    eng.prefill_tokens(prefix_ids, nullptr, nullptr);
    float pm = eng.logits_buf[0];
    for (int v = 1; v < V; ++v) if (eng.logits_buf[v] > pm) pm = eng.logits_buf[v];
    double p_sum_e = 0.0;
#pragma omp parallel for reduction(+:p_sum_e) schedule(static)
    for (int v = 0; v < V; ++v) p_sum_e += std::exp(static_cast<double>(eng.logits_buf[v] - pm));
    double p_lse = static_cast<double>(pm) + std::log(p_sum_e);
    std::vector<float> prefix_last_logits = eng.logits_buf;

    for (size_t ci = 0; ci < choices.size(); ++ci) {
      int c_len = static_cast<int>(choices[ci].size()) - prompt_len;
      double lp_sum = 0.0;
      if (common_len >= prompt_len) {
        lp_sum += static_cast<double>(prefix_last_logits[choices[ci][common_len]]) - p_lse;
      }
      int start_tok = common_len;
      int end_tok = static_cast<int>(choices[ci].size()) - 1;  // inclusive input token index
      if (end_tok >= start_tok) {
        eng.past_len = common_len;
        int suf_pos = start_tok;
        std::vector<float> suf_logits;
        while (suf_pos < end_tok) {
          int rem = end_tok - suf_pos;
          int s_pad = eng.has_s64 ? 64 : (eng.has_s8 ? 8 : 1);
          int chunk = std::min(rem, s_pad);
          eng.forward_chunk(&choices[ci][suf_pos], chunk, s_pad, true, nullptr, &suf_logits);
          for (int j = 0; j < chunk; ++j) {
            int pred_pos = suf_pos + j + 1;
            if (pred_pos >= prompt_len) {
              const float *row = &suf_logits[static_cast<size_t>(j) * V];
              float m = row[0];
              for (int v = 1; v < V; ++v) if (row[v] > m) m = row[v];
              double sum_e = 0.0;
#pragma omp parallel for reduction(+:sum_e) schedule(static)
              for (int v = 0; v < V; ++v) sum_e += std::exp(static_cast<double>(row[v] - m));
              double lse = static_cast<double>(m) + std::log(sum_e);
              lp_sum += static_cast<double>(row[choices[ci][pred_pos]]) - lse;
            }
          }
          suf_pos += chunk;
        }
      }
      double avg_lp = lp_sum / std::max(c_len, 1);
      if (avg_lp > best_score) {
        best_score = avg_lp;
        best_idx = static_cast<int>(ci);
      }
    }

    if (best_idx == gold_idx) ++correct;
    ++total;
    if (total % 25 == 0) {
      double el = QwenRdkEngine::ms_since(t_start) / 1000.0;
      std::printf("ARC-Easy %d: acc=%.2f%% (%.1fs elapsed)\n",
                  total, 100.0 * correct / total, el);
      std::fflush(stdout);
    }
  }
  double el = QwenRdkEngine::ms_since(t_start) / 1000.0;
  std::printf("FINAL RDK BPU ARC-Easy (%d): %.2f%% (%d/%d) in %.1fs\n",
              total, 100.0 * correct / std::max(total, 1), correct, total, el);
  return 0;
}

static int run_ppl_eval(QwenRdkEngine &eng, const std::string &wt_json_path) {
  std::ifstream ifs(wt_json_path);
  if (!ifs) {
    std::cerr << "Cannot open " << wt_json_path << "\n";
    return 1;
  }
  std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  size_t pos = 0;
  while (pos < txt.size() && txt[pos] != '[') ++pos;
  if (pos >= txt.size()) return 1;
  ++pos;

  double nll_sum = 0.0;
  int64_t n_tokens = 0;
  int chunk_idx = 0;
  const int V = eng.cfg.vocab_size;
  int s_pad = eng.has_s64 ? 64 : (eng.has_s8 ? 8 : 1);
  std::vector<float> chunk_logits;
  auto t_start = std::chrono::steady_clock::now();

  while (pos < txt.size()) {
    while (pos < txt.size() && txt[pos] != '[' && txt[pos] != ']') ++pos;
    if (pos >= txt.size() || txt[pos] == ']') break;
    std::vector<int32_t> chunk = parse_int_list(txt, pos);
    if (chunk.size() < 2) continue;

    eng.reset_kv();
    size_t cpos = 0;
    while (cpos < chunk.size()) {
      int rem = static_cast<int>(chunk.size() - cpos);
      int valid = std::min(rem, s_pad);
      eng.forward_chunk(&chunk[cpos], valid, s_pad, true, nullptr, &chunk_logits);
      for (int j = 0; j < valid; ++j) {
        size_t tok_idx = cpos + j;
        if (tok_idx + 1 >= chunk.size()) break;
        const float *row = &chunk_logits[static_cast<size_t>(j) * V];
        float m = row[0];
        for (int v = 1; v < V; ++v) if (row[v] > m) m = row[v];
        double sum_e = 0.0;
#pragma omp parallel for reduction(+:sum_e) schedule(static)
        for (int v = 0; v < V; ++v) sum_e += std::exp(static_cast<double>(row[v] - m));
        double lse = static_cast<double>(m) + std::log(sum_e);
        nll_sum -= static_cast<double>(row[chunk[tok_idx + 1]]) - lse;
        ++n_tokens;
      }
      cpos += valid;
    }
    ++chunk_idx;
    if (chunk_idx % 8 == 0) {
      std::printf("PPL chunk %d (%lld tok): cur_ppl=%.4f (%.1fs)\n",
                  chunk_idx, static_cast<long long>(n_tokens),
                  std::exp(nll_sum / n_tokens), QwenRdkEngine::ms_since(t_start) / 1000.0);
      std::fflush(stdout);
    }
  }
  double el = QwenRdkEngine::ms_since(t_start) / 1000.0;
  std::printf("FINAL RDK BPU WikiText-2 PPL (%lld tok): %.4f in %.1fs\n",
              static_cast<long long>(n_tokens), std::exp(nll_sum / std::max<int64_t>(n_tokens, 1)), el);
  return 0;
}

static int32_t pick_next_token(const float *row, int V,
                               const std::vector<int32_t> &ctx,
                               const std::vector<int32_t> &out_ids,
                               float rep_penalty,
                               std::vector<float> &work_buf) {
  (void)ctx;
  if (rep_penalty <= 1.0001f || out_ids.empty()) {
    int32_t best = 0;
    float bv = row[0];
    for (int32_t v = 1; v < V; ++v) {
      if (row[v] > bv) { bv = row[v]; best = v; }
    }
    return best;
  }
  work_buf.resize(V);
  std::memcpy(work_buf.data(), row, static_cast<size_t>(V) * sizeof(float));

  // Frequency-aware penalty ONLY on tokens generated in this reply (preserves prompt entities like ESP8266)
  // Cap count impact and keep EOS (151645/151643) & formatting newline (198) unpenalized so turns end cleanly
  int win_start = std::max(0, static_cast<int>(out_ids.size()) - 128);
  for (int i = win_start; i < static_cast<int>(out_ids.size()); ++i) {
    int32_t tid = out_ids[i];
    if (tid >= 0 && tid < V && tid != 151645 && tid != 151643 && tid != 198 && tid != 271) {
      float &l = work_buf[tid];
      float p = 1.0f + (rep_penalty - 1.0f) * 0.5f;  // e.g. 1.075 per occurrence in window
      l = (l > 0.0f) ? (l / p) : (l * p);
    }
  }

  // 6-gram anti-cycle block within the current assistant reply
  const int n_out = static_cast<int>(out_ids.size());
  if (n_out >= 5) {
    for (int i = 0; i <= n_out - 6; ++i) {
      if (out_ids[i] == out_ids[n_out - 5] &&
          out_ids[i + 1] == out_ids[n_out - 4] &&
          out_ids[i + 2] == out_ids[n_out - 3] &&
          out_ids[i + 3] == out_ids[n_out - 2] &&
          out_ids[i + 4] == out_ids[n_out - 1]) {
        int32_t banned = out_ids[i + 5];
        if (banned >= 0 && banned < V && banned != 151645 && banned != 151643) {
          work_buf[banned] = -1e30f;
        }
      }
    }
  }

  int32_t best = 0;
  float bv = work_buf[0];
  for (int32_t v = 1; v < V; ++v) {
    if (work_buf[v] > bv) { bv = work_buf[v]; best = v; }
  }
  return best;
}

static void run_generate(QwenRdkEngine &eng, std::vector<int32_t> ctx, int n_gen,
                         int decode_s_pad, bool spec_ngram, bool stream_toks,
                         std::vector<int32_t> *out_ids_ptr, double *gen_ms_ptr,
                         int *spec_steps_ptr = nullptr,
                         std::vector<int32_t> *kv_tokens_ptr = nullptr,
                         float rep_penalty = 1.0f,
                         int n_gen_hard = -1,
                         const char **stop_reason_ptr = nullptr) {
  const int V = eng.cfg.vocab_size;
  const int hard_limit = (n_gen_hard > n_gen) ? n_gen_hard : n_gen;
  bool adaptive_announced = false;
  bool hit_eos = false;
  bool hit_ctx = false;
  std::vector<int32_t> out_ids;
  std::vector<float> spec_logits;
  std::vector<float> work_buf;
  int32_t nxt = pick_next_token(eng.logits_buf.data(), V, ctx, out_ids, rep_penalty, work_buf);
  int steps = 0;

  auto maybe_announce_adaptive = [&]() {
    if (!adaptive_announced && hard_limit > n_gen && static_cast<int>(out_ids.size()) >= n_gen) {
      adaptive_announced = true;
      if (stream_toks) {
        std::printf("ADAPTIVE %d %d\n", n_gen, hard_limit);
        std::fflush(stdout);
      }
    }
  };

  auto find_draft = [&](int32_t next_tok, std::vector<int32_t> &draft) {
    draft.clear();
    draft.push_back(next_tok);
    if (!spec_ngram || decode_s_pad != 8 || ctx.size() < 4) return;
    int32_t prev_tok = ctx.back();
    int n = static_cast<int>(ctx.size());
    for (int i = n - 2; i >= 1; --i) {
      if (ctx[i - 1] == prev_tok && ctx[i] == next_tok) {
        int max_k = std::min(4, n - 1 - i);
        for (int k = 1; k <= max_k; ++k) {
          int32_t dt = ctx[i + k];
          if (dt == 151645 || dt == 151643) break;
          draft.push_back(dt);
        }
        return;
      }
    }
  };

  auto t1 = std::chrono::steady_clock::now();
  while (static_cast<int>(out_ids.size()) < hard_limit) {
    if (nxt == 151645 || nxt == 151643) { hit_eos = true; break; }
    if (eng.past_len + decode_s_pad >= eng.max_ctx) { hit_ctx = true; break; }
    maybe_announce_adaptive();

    std::vector<int32_t> draft;
    find_draft(nxt, draft);
    int dlen = static_cast<int>(draft.size());
    dlen = std::min(dlen, std::max(1, hard_limit - static_cast<int>(out_ids.size())));

    if (dlen == 1) {
      out_ids.push_back(nxt);
      ctx.push_back(nxt);
      if (stream_toks) { std::printf("TOK %d\n", nxt); std::fflush(stdout); }
      if (static_cast<int>(out_ids.size()) >= hard_limit) break;
      eng.forward_chunk(&nxt, 1, decode_s_pad, true);
      if (kv_tokens_ptr) kv_tokens_ptr->push_back(nxt);
      nxt = pick_next_token(eng.logits_buf.data(), V, ctx, out_ids, rep_penalty, work_buf);
      ++steps;
    } else {
      int orig_past = eng.past_len;
      eng.forward_chunk(draft.data(), dlen, decode_s_pad, true, nullptr, &spec_logits);
      ++steps;
      // draft[0] (= nxt) is already verified before this call
      out_ids.push_back(draft[0]);
      ctx.push_back(draft[0]);
      if (stream_toks) { std::printf("TOK %d\n", draft[0]); std::fflush(stdout); }

      int32_t next_pred = 0;
      int accepted = 1;
      for (int j = 0; j < dlen - 1; ++j) {
        next_pred = pick_next_token(&spec_logits[static_cast<size_t>(j) * V], V, ctx, out_ids, rep_penalty, work_buf);
        if (next_pred == draft[j + 1] && static_cast<int>(out_ids.size()) < hard_limit) {
          maybe_announce_adaptive();
          out_ids.push_back(draft[j + 1]);
          ctx.push_back(draft[j + 1]);
          if (stream_toks) { std::printf("TOK %d\n", draft[j + 1]); std::fflush(stdout); }
          ++accepted;
        } else {
          break;
        }
      }
      if (accepted == dlen) {
        next_pred = pick_next_token(&spec_logits[static_cast<size_t>(dlen - 1) * V], V, ctx, out_ids, rep_penalty, work_buf);
      }
      eng.past_len = orig_past + accepted;
      if (kv_tokens_ptr) {
        kv_tokens_ptr->resize(orig_past);
        for (int a = 0; a < accepted; ++a) kv_tokens_ptr->push_back(draft[a]);
      }
      nxt = next_pred;
    }
  }
  *gen_ms_ptr = QwenRdkEngine::ms_since(t1);
  if (stop_reason_ptr) {
    *stop_reason_ptr = hit_eos ? (adaptive_announced ? "adaptive_eos" : "eos")
                               : (hit_ctx ? "ctx_limit" : "max_tokens");
  }
  if (out_ids_ptr) *out_ids_ptr = std::move(out_ids);
  if (spec_steps_ptr) *spec_steps_ptr = steps;
}

static int run_gsm8k_eval(QwenRdkEngine &eng, const std::string &json_path, int n_gen,
                          int decode_s_pad, bool spec_ngram, float rep_penalty, int n_gen_hard) {
  std::ifstream ifs(json_path);
  if (!ifs) {
    std::cerr << "Cannot open " << json_path << "\n";
    return 1;
  }
  std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  size_t pos = 0;
  int count = 0;
  auto t_start = std::chrono::steady_clock::now();

  while (true) {
    size_t idx_key = txt.find("\"idx\":", pos);
    if (idx_key == std::string::npos) break;
    pos = idx_key + 6;
    int item_idx = std::atoi(txt.c_str() + pos);
    size_t ids_key = txt.find("\"ids\":", pos);
    if (ids_key == std::string::npos) break;
    pos = ids_key + 6;
    std::vector<int32_t> ids = parse_int_list(txt, pos);

    auto t0 = std::chrono::steady_clock::now();
    eng.prefill_tokens(ids);
    double ttft_ms = QwenRdkEngine::ms_since(t0);
    std::vector<int32_t> out_ids;
    double gen_ms = 0.0;
    const char *reason = "eos";
    run_generate(eng, ids, n_gen, decode_s_pad, spec_ngram, false, &out_ids, &gen_ms,
                 nullptr, nullptr, rep_penalty, n_gen_hard, &reason);
    std::printf("GSM8K_ITEM idx=%d ttft=%.1f gen_ms=%.1f tok=%zu reason=%s OUT_IDS:",
                item_idx, ttft_ms, gen_ms, out_ids.size(), reason);
    for (size_t i = 0; i < out_ids.size(); ++i) std::printf("%s%d", i ? "," : "", out_ids[i]);
    std::printf("\n");
    std::fflush(stdout);
    ++count;
  }
  double el = QwenRdkEngine::ms_since(t_start) / 1000.0;
  std::printf("GSM8K_DONE count=%d elapsed=%.1fs\n", count, el);
  return 0;
}

int main(int argc, char **argv) {
  std::string cpu_weights = "weights_rdk/qwen25_cpu_q8.bin";
  std::string cpu_mlps = "";
  std::string bin_dir = "bin";
  std::string mode = "bench";
  std::string arg_file = "";
  std::string prompt_ids_str = "";
  int n_gen = 64;
  int n_gen_hard = -1;
  int n_prefill = 64;
  int threads = 4;
  bool use_s1 = true;
  bool use_s64 = false;
  bool use_s8 = false;
  bool spec_ngram = false;
  bool adaptive_gen = false;
  float rep_penalty = -1.0f;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--cpu-weights" && i + 1 < argc) cpu_weights = argv[++i];
    else if (a == "--cpu-mlps" && i + 1 < argc) cpu_mlps = argv[++i];
    else if (a == "--bin-dir" && i + 1 < argc) bin_dir = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--file" && i + 1 < argc) arg_file = argv[++i];
    else if (a == "--ids" && i + 1 < argc) prompt_ids_str = argv[++i];
    else if (a == "--n-gen" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
    else if (a == "--n-gen-hard" && i + 1 < argc) n_gen_hard = std::atoi(argv[++i]);
    else if (a == "--adaptive") { adaptive_gen = true; }
    else if (a == "--n-prefill" && i + 1 < argc) n_prefill = std::atoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    else if (a == "--s64-only") { use_s1 = false; use_s64 = true; use_s8 = false; }
    else if (a == "--s8-only") { use_s1 = false; use_s64 = false; use_s8 = true; }
    else if (a == "--s1-only") { use_s1 = true; use_s64 = false; use_s8 = false; }
    else if (a == "--spec-ngram") { spec_ngram = true; }
    else if (a == "--rep-penalty" && i + 1 < argc) { rep_penalty = std::strtof(argv[++i], nullptr); }
  }
  if (n_gen <= 0) {
    n_gen = 256;
    adaptive_gen = true;
  }
  if (n_gen_hard < n_gen) {
    n_gen_hard = adaptive_gen ? std::max(n_gen, 1536) : n_gen;
  }
  if (rep_penalty < 0.0f) {
    rep_penalty = (mode == "repl") ? 1.15f : 1.0f;
  }

  if ((mode == "arc" || mode == "ppl") && !use_s8 && !use_s64) {
    // ARC-Easy & PPL use large prefill bucket to fit cleanly in 620MB ION
    use_s1 = false;
    use_s64 = true;
  }

  omp_set_num_threads(threads);

  auto t_load = std::chrono::steady_clock::now();
  QwenRdkEngine eng;
  eng.load_cpu_weights(cpu_weights);
  if (!cpu_mlps.empty()) eng.load_cpu_mlps(cpu_mlps);
  eng.load_bpu_dir(bin_dir, use_s1, use_s64, use_s8);
  std::printf("Loaded CPU Q%d_0 + BPU (s1=%d, s8=%d, s64=%d) in %.2f s\n",
              eng.embed_quant_version == 2 ? 4 : 8,
              int(use_s1), int(use_s8), int(use_s64),
              QwenRdkEngine::ms_since(t_load) / 1000.0);
  std::fflush(stdout);

  int decode_s_pad = use_s1 ? 1 : (use_s8 ? 8 : 64);

  if (mode == "bench") {
    std::vector<int32_t> p_ids(n_prefill, 151644);
    TimingStats p_stats;
    auto t0 = std::chrono::steady_clock::now();
    eng.prefill_tokens(p_ids, &p_stats);
    double p_ms = QwenRdkEngine::ms_since(t0);

    TimingStats d_stats;
    int32_t nxt = eng.argmax_logits();
    double d_ms = 0.0;
    if (n_gen > 0) {
      auto t1 = std::chrono::steady_clock::now();
      for (int k = 0; k < n_gen; ++k) {
        eng.forward_chunk(&nxt, 1, decode_s_pad, true, &d_stats);
        nxt = eng.argmax_logits();
      }
      d_ms = QwenRdkEngine::ms_since(t1);
    }

    std::printf("\n=== RDK X3 HYBRID CPU+BPU BENCHMARK ===\n");
    std::printf("Prefill (%d tok): %.2f ms (%.2f tok/s)\n", n_prefill, p_ms, 1000.0 * n_prefill / p_ms);
    std::printf("  Breakdown -> BPU_QKV=%.1fms BPU_O=%.1fms BPU_MLP=%.1fms CPU_Norm=%.1fms CPU_Attn=%.1fms CPU_Head=%.1fms\n",
                p_stats.bpu_qkv_ms, p_stats.bpu_oproj_ms, p_stats.bpu_mlp_ms,
                p_stats.cpu_norm_res_ms, p_stats.cpu_attn_ms, p_stats.cpu_lmhead_ms);
    if (p_stats.cpu_mlp_ms > 0.0) {
      std::printf("  CPU_MLP_Offload -> %.1fms\n", p_stats.cpu_mlp_ms);
    }
    if (n_gen > 0) {
      std::printf("Decode (%d tok): %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
                  n_gen, d_ms, 1000.0 * n_gen / d_ms, d_ms / n_gen);
      std::printf("  Per-tok -> BPU_QKV=%.2fms BPU_O=%.2fms BPU_MLP=%.2fms CPU_Norm=%.2fms CPU_Attn=%.2fms CPU_Head=%.2fms\n",
                  d_stats.bpu_qkv_ms / n_gen, d_stats.bpu_oproj_ms / n_gen, d_stats.bpu_mlp_ms / n_gen,
                  d_stats.cpu_norm_res_ms / n_gen, d_stats.cpu_attn_ms / n_gen, d_stats.cpu_lmhead_ms / n_gen);
      if (d_stats.cpu_mlp_ms > 0.0) {
        std::printf("  Per-tok CPU_MLP_Offload -> %.2fms\n", d_stats.cpu_mlp_ms / n_gen);
      }
    }
  } else if (mode == "arc") {
    return run_arc_eval(eng, arg_file);
  } else if (mode == "ppl") {
    return run_ppl_eval(eng, arg_file);
  } else if (mode == "gsm8k") {
    return run_gsm8k_eval(eng, arg_file, n_gen, decode_s_pad, spec_ngram, rep_penalty, n_gen_hard);
  } else if (mode == "gen") {
    std::vector<int32_t> ids;
    std::stringstream ss(prompt_ids_str);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) ids.push_back(std::atoi(tok.c_str()));
    }
    auto t0 = std::chrono::steady_clock::now();
    eng.prefill_tokens(ids);
    double ttft_ms = QwenRdkEngine::ms_since(t0);
    std::vector<int32_t> out_ids;
    double gen_ms = 0.0;
    int steps = 0;
    run_generate(eng, ids, n_gen, decode_s_pad, spec_ngram, false, &out_ids, &gen_ms, &steps, nullptr, rep_penalty);
    std::printf("TTFT_MS: %.2f\n", ttft_ms);
    std::printf("GEN_TOK_S: %.2f (steps=%d, tok=%zu)\n",
                out_ids.empty() ? 0.0 : 1000.0 * out_ids.size() / gen_ms, steps, out_ids.size());
    std::printf("OUT_IDS:");
    for (size_t i = 0; i < out_ids.size(); ++i) std::printf("%s%d", i ? "," : "", out_ids[i]);
    std::printf("\n");
  } else if (mode == "repl") {
    std::printf("READY\n");
    std::fflush(stdout);
    std::vector<int32_t> cached_kv_tokens;
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line == "QUIT") break;
      if (line.rfind("NGEN ", 0) == 0) {
        int soft = 256;
        int hard = -1;
        std::stringstream ss(line.c_str() + 5);
        ss >> soft;
        if (!(ss >> hard)) {
          hard = adaptive_gen ? std::max(soft, 1536) : soft;
        }
        if (soft <= 0) {
          soft = 256;
          if (hard <= 0) hard = 1536;
        }
        if (hard < soft) hard = soft;
        n_gen = soft;
        n_gen_hard = hard;
        adaptive_gen = (n_gen_hard > n_gen);
        std::printf("NGEN_OK %d %d\n", n_gen, n_gen_hard);
        std::fflush(stdout);
        continue;
      }
      if (line == "CLEAR") {
        cached_kv_tokens.clear();
        eng.reset_kv();
        std::printf("CLEARED\n");
        std::fflush(stdout);
        continue;
      }
      std::vector<int32_t> ids;
      std::stringstream ss(line);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back(std::atoi(tok.c_str()));
      }
      if (ids.empty()) {
        std::printf("DONE 0 0.00 0.00\n");
        std::fflush(stdout);
        continue;
      }
      int common = 0;
      int max_common = std::min(static_cast<int>(cached_kv_tokens.size()),
                                std::max(0, static_cast<int>(ids.size()) - 1));
      while (common < max_common && cached_kv_tokens[common] == ids[common]) {
        ++common;
      }
      int new_toks = static_cast<int>(ids.size()) - common;
      auto t0 = std::chrono::steady_clock::now();
      eng.past_len = common;
      cached_kv_tokens.resize(common);
      eng.prefill_suffix(ids.data() + common, new_toks);
      cached_kv_tokens.insert(cached_kv_tokens.end(), ids.begin() + common, ids.end());
      double ttft_ms = QwenRdkEngine::ms_since(t0);
      std::printf("TTFT %.1fms (%d new / %zu ctx, cached %d)\n", ttft_ms, new_toks, ids.size(), common);
      std::fflush(stdout);

      std::vector<int32_t> out_ids;
      double gen_ms = 0.0;
      const char *stop_reason = "eos";
      run_generate(eng, ids, n_gen, decode_s_pad, spec_ngram, true, &out_ids, &gen_ms,
                   nullptr, &cached_kv_tokens, rep_penalty, n_gen_hard, &stop_reason);
      int gen_cnt = static_cast<int>(out_ids.size());
      double tps = gen_cnt > 0 ? (1000.0 * gen_cnt / gen_ms) : 0.0;
      std::printf("DONE %d %.1fms %.2f tok/s %s\n", gen_cnt, gen_ms, tps, stop_reason);
      std::fflush(stdout);
    }
  }
  return 0;
}

