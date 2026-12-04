"""Standalone Offline Qwen2.5 ChatML CLI running on RDK X3 CPU+BPU Engine.

Uses `tokenizers` if available on the host, or a zero-dependency pure-Python
byte-level BPE implementation directly from `weights_rdk/tokenizer/tokenizer.json`.
Keeps `qwen_rdk_engine --mode repl` resident in memory across turns.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class StandaloneQwenTokenizer:
    """Zero-dependency tokenizer loading HF `tokenizer.json`."""

    def __init__(self, tokenizer_json_path: Path):
        data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.id_to_token: Dict[int, str] = {v: k for k, v in self.vocab.items()}

        self.added_tokens: Dict[str, int] = {}
        for item in data.get("added_tokens", []):
            self.added_tokens[item["content"]] = int(item["id"])
            self.id_to_token[int(item["id"])] = item["content"]

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for idx, m in enumerate(data["model"]["merges"]):
            pair = tuple(m) if isinstance(m, list) else tuple(m.split(" "))
            self.bpe_ranks[pair] = idx

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.cache: Dict[str, List[str]] = {}

        # Qwen2 pre-tokenizer regex (no `regex` package dependency)
        if self.added_tokens:
            escaped = sorted((re.escape(k) for k in self.added_tokens), key=len, reverse=True)
            self.special_re = re.compile("(" + "|".join(escaped) + ")")
        else:
            self.special_re = None

        self.pat = re.compile(
            r"""'(?:[sdmt]|ll|ve|re)|[^\r\n\w]?\w+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
        )

    def _bpe(self, token: str) -> List[str]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return list(word)

        while True:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = None
            best_rank = 10**12
            for p in pairs:
                r = self.bpe_ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best = p
            if best is None:
                break
            first, second = best
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        res = list(word)
        self.cache[token] = res
        return res

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        parts = self.special_re.split(text) if self.special_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self.added_tokens:
                ids.append(self.added_tokens[part])
                continue
            for m in self.pat.findall(part):
                tok_str = "".join(self.byte_encoder[b] for b in m.encode("utf-8"))
                for bpe_tok in self._bpe(tok_str):
                    if bpe_tok in self.vocab:
                        ids.append(self.vocab[bpe_tok])
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        special_ids = set(self.added_tokens.values())
        chunks = []
        for tid in ids:
            if skip_special_tokens and tid in special_ids:
                continue
            s = self.id_to_token.get(tid, "")
            if tid in special_ids:
                chunks.append(s.encode("utf-8"))
            else:
                chunks.append(bytes([self.byte_decoder[c] for c in s if c in self.byte_decoder]))
        return b"".join(chunks).decode("utf-8", errors="replace")


def load_tokenizer(tok_dir: Path):
    tok_json = tok_dir / "tokenizer.json"
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(tok_json))
        return tk, True
    except Exception:
        return StandaloneQwenTokenizer(tok_json), False


def format_chatml(history: List[Tuple[str, str]], system_prompt: str) -> str:
    parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>\n"]
    for user_msg, asst_msg in history:
        parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n")
        if asst_msg is not None:
            parts.append(f"<|im_start|>assistant\n{asst_msg}<|im_end|>\n")
        else:
            parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Offline Qwen2.5-0.5B RDK X3 BPU Chatbot")
    parser.add_argument("--engine", default="./build/qwen_rdk_engine")
    parser.add_argument("--cpu-weights", default="weights_rdk/qwen25_cpu_q8row.bin")
    parser.add_argument("--cpu-mlps", default="auto", help="Optional selective CPU MLP weights ('auto', 'none', or path)")
    parser.add_argument("--bin-dir", default="bin")
    parser.add_argument("--tok-dir", type=Path, default=Path("weights_rdk/tokenizer"))
    parser.add_argument("--bucket", default="s8", choices=["s8", "s1", "s64"], help="BPU static shape bucket")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--system", default="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    parser.add_argument("--prompt", default=None, help="Run one prompt non-interactively and exit")
    parser.add_argument("--spec-ngram", action="store_true", help="Enable lossless S=8 N-gram speculative verification")
    args = parser.parse_args()

    tok, is_fast = load_tokenizer(args.tok_dir)
    print(f"[Tokenizer] Loaded {'fast `tokenizers`' if is_fast else 'standalone pure-Python BPE'} from {args.tok_dir}")

    cmd = [
        args.engine,
        "--mode", "repl",
        "--cpu-weights", args.cpu_weights,
        "--bin-dir", args.bin_dir,
        f"--{args.bucket}-only",
        "--n-gen", str(args.max_tokens),
        "--threads", str(args.threads),
    ]
    if args.spec_ngram:
        cmd.append("--spec-ngram")
    mlp_path = args.cpu_mlps
    if mlp_path == "auto":
        default_mlp = Path("weights_rdk/qwen25_mlp_l02_03_05_q8row.bin")
        mlp_path = str(default_mlp) if (args.bucket in ("s8", "s1") and default_mlp.exists()) else ""
    if mlp_path and mlp_path.lower() != "none":
        cmd.extend(["--cpu-mlps", mlp_path])
    print(f"[Engine] Launching: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    # Wait for READY signal from C++ engine
    while True:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read()
            raise RuntimeError(f"Engine exited early:\n{err}")
        line = line.strip()
        if line == "READY":
            break
        print(f"  {line}")

    history: List[Tuple[str, str]] = []
    print("\n=== Qwen2.5-0.5B-Instruct (RDK X3 Bernoulli2 BPU + ARM NEON) ===")
    print("Type your message (or `/clear` to reset context, `/quit` to exit).\n")

    def run_turn(user_text: str):
        history.append((user_text, None))
        prompt_str = format_chatml(history, args.system)
        enc = tok.encode(prompt_str)
        ids = enc.ids if is_fast else enc
        # Trim oldest turns if approaching context limit (max_ctx=2048)
        while len(ids) > 1850 and len(history) > 1:
            history.pop(0)
            prompt_str = format_chatml(history, args.system)
            enc = tok.encode(prompt_str)
            ids = enc.ids if is_fast else enc

        proc.stdin.write(",".join(str(x) for x in ids) + "\n")
        proc.stdin.flush()

        out_ids: List[int] = []
        ttft_info = ""
        printed_len = 0
        print("Assistant> ", end="", flush=True)
        while True:
            resp = proc.stdout.readline()
            if not resp:
                break
            resp = resp.strip()
            if resp.startswith("TTFT "):
                ttft_info = resp
            elif resp.startswith("TOK "):
                tid = int(resp[4:])
                out_ids.append(tid)
                full_txt = tok.decode(out_ids, skip_special_tokens=True)
                if len(full_txt) > printed_len:
                    print(full_txt[printed_len:], end="", flush=True)
                    printed_len = len(full_txt)
            elif resp.startswith("DONE "):
                print(f"\n  [{ttft_info} | {resp}]")
                break
        final_reply = tok.decode(out_ids, skip_special_tokens=True)
        history[-1] = (user_text, final_reply)

    try:
        if args.prompt is not None:
            run_turn(args.prompt)
        else:
            while True:
                try:
                    u = input("You> ").strip()
                except EOFError:
                    break
                if not u:
                    continue
                if u in ("/quit", "/exit"):
                    break
                if u == "/clear":
                    history.clear()
                    proc.stdin.write("CLEAR\n")
                    proc.stdin.flush()
                    while True:
                        r = proc.stdout.readline().strip()
                        if not r or r == "CLEARED":
                            break
                    print("[Context cleared]")
                    continue
                run_turn(u)
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
