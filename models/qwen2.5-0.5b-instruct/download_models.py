#!/usr/bin/env python3
"""Download pre-compiled Qwen2.5-0.5B-Instruct BPU binaries & CPU weights from GitHub Releases."""

import argparse
import hashlib
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path

DEFAULT_TAG = "v1.0.0"

ASSETS = {
    "s8": "qwen2.5-0.5b-rdk-x3-s8-hybrid.tar.gz",
    "s1": "qwen2.5-0.5b-rdk-x3-bpu-s1.tar.gz",
    "s64": "qwen2.5-0.5b-rdk-x3-bpu-s64.tar.gz",
}


def detect_github_repo() -> str:
    try:
        url = subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        # Handle https://github.com/OWNER/REPO(.git) or git@github.com:OWNER/REPO(.git)
        if "github.com" in url:
            part = url.split("github.com")[-1].lstrip(":/").removesuffix(".git")
            if "/" in part:
                return part
    except Exception:
        pass
    return "riCk97306/rdk-x3-bpu-model-hub"


def download_file(url: str, dst: Path):
    print(f"Downloading {url} -> {dst.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "rdk-x3-bpu-downloader"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as f:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(100 * done / total)
                if pct // 10 != last_pct // 10:
                    last_pct = pct
                    print(f"  {pct}% ({done // (1024*1024)} / {total // (1024*1024)} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download RDK X3 BPU pre-compiled model bundles from GitHub Releases")
    parser.add_argument("--repo", default=detect_github_repo(), help="GitHub OWNER/REPO (default: riCk97306/rdk-x3-bpu-model-hub)")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="Release tag (default: v1.0.0)")
    parser.add_argument("--bucket", default="s8", choices=["s8", "s1", "s64", "all"], help="Which bundle(s) to install")
    parser.add_argument("--keep-archives", action="store_true", help="Keep downloaded .tar.gz archives after extraction")
    args = parser.parse_args()

    if not args.repo:
        raise SystemExit("Pass --repo OWNER/REPO (or run inside a git clone with GitHub origin remote).")

    here = Path(__file__).resolve().parent
    dl_dir = here / "_downloads"
    dl_dir.mkdir(exist_ok=True)

    wanted = ["s8", "s1", "s64"] if args.bucket == "all" else (["s8", args.bucket] if args.bucket != "s8" else ["s8"])
    base_url = f"https://github.com/{args.repo}/releases/download/{args.tag}"

    # Optional checksum verification if SHA256SUMS.txt exists in release
    sums = {}
    try:
        sum_url = f"{base_url}/SHA256SUMS.txt"
        with urllib.request.urlopen(sum_url, timeout=15) as r:
            for ln in r.read().decode("utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if len(parts) == 2:
                    sums[parts[1].lstrip("*")] = parts[0].lower()
    except Exception:
        pass

    for key in wanted:
        fname = ASSETS[key]
        arc_path = dl_dir / fname
        download_file(f"{base_url}/{fname}", arc_path)
        if fname in sums:
            sha = hashlib.sha256()
            with open(arc_path, "rb") as f:
                for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    sha.update(blk)
            h = sha.hexdigest().lower()
            if h != sums[fname]:
                raise RuntimeError(f"SHA256 mismatch for {fname}: got {h}, expected {sums[fname]}")
            print(f"  Verified SHA256 for {fname}")
        print(f"  Extracting {fname}...")
        with tarfile.open(arc_path, "r:gz") as tf:
            base_resolved = here.resolve()
            for m in tf.getmembers():
                if m.issym() or m.islnk():
                    raise RuntimeError(f"Refusing symlink/hardlink in archive: {m.name}")
                target_p = (base_resolved / m.name).resolve()
                if os.path.commonpath([str(base_resolved), str(target_p)]) != str(base_resolved):
                    raise RuntimeError(f"Refusing path traversal in archive: {m.name}")
            if hasattr(tarfile, "data_filter"):
                tf.extractall(here, filter="data")
            else:
                tf.extractall(here)
        if not args.keep_archives:
            arc_path.unlink()

    if not args.keep_archives and dl_dir.exists() and not any(dl_dir.iterdir()):
        dl_dir.rmdir()
    print("\nReady! Next run:\n  cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4\n  python3 rdk_web.py --host 0.0.0.0 --port 8080")


if __name__ == "__main__":
    main()

