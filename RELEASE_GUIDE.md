# GitHub Publishing & Release Guide (`riCk97306/rdk-x3-bpu-model-hub`)

## 1. Repository Visibility & GitHub Topics
- **Repository:** `https://github.com/riCk97306/rdk-x3-bpu-model-hub`
- When ready to publish (currently **Private**), go to **Settings → Danger Zone → Change visibility → Make public**.
- Under **About (gear icon) → Topics**, add:
  `d-robotics`, `rdk-x3`, `bernoulli2`, `bpu`, `edge-ai`, `llm`, `qwen2-5`, `arm-neon`, `cpp17`, `quantization`, `offline-ai`

## 2. Push Full Commit History & `v1.0.0` Tag
`origin` is already configured inside `github_release_repo/`:

```bash
cd github_release_repo
git push -u origin main
git push origin v1.0.0
```

## 3. Upload Compiled Model Bundles to GitHub Releases (`v1.0.0`)
Go to **Releases → Draft a new release**, select tag **`v1.0.0`**, and upload all 4 files from the companion `github_release_assets` folder:
- `qwen2.5-0.5b-rdk-x3-s8-hybrid.tar.gz` (`437.9 MB`) — Recommended starter pack (`bin/s8` + `q8row` CPU head + 3-MLP offload + tokenizer)
- `qwen2.5-0.5b-rdk-x3-bpu-s1.tar.gz` (`288.8 MB`) — Fast-decode BPU bucket (`bin/s1`)
- `qwen2.5-0.5b-rdk-x3-bpu-s64.tar.gz` (`288.7 MB`) — Max-accuracy batch-prefill BPU bucket (`bin/s64`)
- `SHA256SUMS.txt`

Or via GitHub CLI (`gh`):
```bash
gh release create v1.0.0 ../github_release_assets/*.tar.gz ../github_release_assets/SHA256SUMS.txt \
  --repo riCk97306/rdk-x3-bpu-model-hub \
  --title "v1.0.0 — Qwen2.5-0.5B-Instruct on D-Robotics RDK X3 BPU" \
  --notes "Offline hybrid Bernoulli2 BPU + ARM NEON runtime, LAN Web Chat UI, and compiled S=1 / S=8 / S=64 model bundles. Built for @D-Robotics RDK X3."
```
