<h1 align="center">🎬 VidSearch</h1>
<p align="center"><b>Search inside videos with plain English.</b><br>
<code>"person in a red shirt"</code> → <code>2:31</code></p>

<p align="center">
<img src="https://img.shields.io/badge/license-MIT-blue">
<img src="https://img.shields.io/badge/python-3.9+-green">
<img src="https://img.shields.io/badge/PRs-welcome-brightgreen">
<a href="https://github.com/sponsors/Md-Sifat-Bin-Jibon"><img src="https://img.shields.io/badge/sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors"></a>
</p>

<p align="center">
<a href="https://colab.research.google.com/github/Md-Sifat-Bin-Jibon/vidsearch/blob/main/examples/tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

<p align="center"><img src="docs/demo.gif" alt="VidSearch demo: searching what is seen, said and shown on screen" width="800"></p>

## ⚡ Quickstart
```bash
pip install git+https://github.com/Md-Sifat-Bin-Jibon/vidsearch
# after the first PyPI release: pip install vidsearch
vidsearch index ./my_videos          # file or folder
vidsearch index ./my_videos --device cuda   # pin the encoder device: cpu | cuda | mps (default: auto)
vidsearch search "dog jumping into a pool"
vidsearch search "dog jumping into a pool" --video 'beach*'   # restrict results to matching videos (name or glob, repeatable)
vidsearch search "dog jumping into a pool" --export clips/   # save a +/-3s clip per hit (needs ffmpeg)
vidsearch search --image photo.jpg        # find closest moments by image
vidsearch search "dog" --html report.html # export results with thumbnails
vidsearch info                            # show what an index contains (encoder, frames, videos, ...)
```
> If `vidsearch` isn't found, use `python -m vidsearch` instead.
```
    0:42  0.183  /videos/summer.mp4
    3:15  0.171  /videos/party.mp4
```

If `vidsearch info` reports a corrupt or incomplete index, check the reported file or setting.
If needed, re-index the original videos into a new directory with `vidsearch index <path> --out <new-index>`.

### 🗣 Search what's said, too
```bash
pip install "vidsearch[speech]"
vidsearch index ./my_videos --transcribe
vidsearch search "nine billion dollars"            # hybrid: visuals + speech
vidsearch search "nine billion dollars" --mode speech
```

### 🔤 Search on-screen text (captions, slides, titles)
```bash
pip install "vidsearch[ocr]"
vidsearch index ./my_videos --ocr --ocr-langs en,bn
vidsearch search "9 billion" --mode text
```

### Docker (CPU)
```bash
docker build -t vidsearch .
docker run --rm -v "$PWD/videos:/videos" -v "$PWD/index:/index" vidsearch index /videos -o /index
docker run --rm -v "$PWD/videos:/videos" -v "$PWD/index:/index" vidsearch search "dog jumping into a pool" --db /index
```
Mount your video folder at `/videos` and keep the index in a mounted folder so it survives between runs. The image is CPU-only (no CUDA wheels); for GPU use, install the CUDA torch wheels instead.

### Python
```python
from vidsearch import VidSearch
vs = VidSearch()
vs.add_path("clip.mp4")
print(vs.search("sunset over the ocean"))
```

## 🧠 How it works
```
video ─► frames (1 fps) ─► SigLIP image vectors ─► index
query ─► SigLIP text vector ─────────────────────► nearest frames ─► timestamps
```

## 🧩 Plugin architecture
| Component | Built-in | Add yours in |
|---|---|---|
| Encoder | `siglip` | `vidsearch/encoders/` |
| Index | `numpy`, `faiss`, `chroma` | `vidsearch/indexes/` |
| Extractor | `fixed_fps`, `pyav` | `vidsearch/extractors/` |

For sparse sampling, install `pip install ".[pyav]"` and run
`vidsearch index video.mp4 --extractor pyav --fps 1`. Samples use the first frame
at or after each interval and report its presentation time relative to the first frame.
If a frame spans several sample times, it is emitted once. The extractor decodes
MPEG-TS sequentially and can seek across keyframe intervals in MP4/MOV files.

## 🗺️ Roadmap
- [ ] Scene-change frame extraction
- [x] Whisper transcript search (hybrid)
- [x] Gradio web UI + Hugging Face Space
- [ ] YouTube URL source
- [ ] Multilingual queries (Bangla, Hindi, …)
- [ ] Search by example image
- [ ] Chroma / Qdrant / LanceDB backends
- [ ] Benchmarks (CPU vs GPU)

## ❓ FAQ

<details>
<summary><b>Does it use my GPU?</b></summary>

Yes, automatically. Torch detects CUDA and the SigLIP encoder runs on the GPU when one is available, otherwise it falls back to CPU. Indexing speed scales with your device: roughly real-time on a modern GPU and much slower on CPU (a few frames per second). For CPU-only boxes, consider a lower `--fps` (e.g. `0.5`) or a smaller `--model`.
</details>

<details>
<summary><b>How big is the model?</b></summary>

The default encoder is SigLIP ViT-B-16, a few hundred MB as a checkpoint. It downloads once from Hugging Face into your local HF cache, then every later run reuses it. A bigger `--model` (e.g. `ViT-SO400M-14-SigLIP-384`) is more accurate but noticeably larger and slower.
</details>

<details>
<summary><b>Does it work offline?</b></summary>

Yes, after the first model download. Indexing and searching are local operations; the only network access is fetching the model checkpoint (and Whisper/EasyOCR models if you opt into `--transcribe`/`--ocr`), which is cached afterwards. There is no telemetry anywhere in the pipeline.
</details>

<details>
<summary><b>Do my videos leave my machine?</b></summary>

No. Frames, transcripts, and the index itself never leave your machine — there is no upload step and no cloud service. The saved index is plain `.npy` + JSON files (or a local Chroma/Faiss store) in the folder you choose (default `.vidsearch`).
</details>

<details>
<summary><b>Where should I put the index? Can I move it?</b></summary>

Keep it in a folder you control (`-o /some/path`). The index is portable between machines with the same OS you built it on — copy the folder and point `--db` at it, or open it with `VidSearch.load(path)` in Python. In Docker, mount it as a volume so it survives between runs.
</details>

<details>
<summary><b>Why are my scores so low?</b></summary>

SigLIP image-text cosine similarity lives on a small scale: roughly 0.10–0.30 is a confident match and unrelated frames sit near 0.00–0.05. Compare the top hits against each other rather than expecting 0.9+ scores. If everything looks weak, try rephrasing the query, raising `--fps`, or a bigger `--model`.
</details>

## 🤝 Contributing
New here? Grab a [`good first issue`](../../issues?q=label%3A%22good+first+issue%22). See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) (code quality & security rules).

## 💖 Sponsors
VidSearch is free and open source. If it saves you time, or your company builds on it, please consider **[sponsoring](https://github.com/sponsors/Md-Sifat-Bin-Jibon)**. It funds GPU time, new features and maintenance.

| Tier | Perk |
|---|---|
| ☕ Supporter ($5/mo) | Sponsor badge + thanks in release notes |
| 🚀 Backer ($25/mo) | Your name/logo in this README |
| 🏢 Company ($100/mo) | Logo at the top + priority on feature requests |
| 💎 Partner ($500/mo) | Monthly call + integration help |

<!-- sponsors -->_Be the first sponsor!_<!-- /sponsors -->

## 📄 License
MIT © [FluvoSoft](https://www.fluvosoft.com)
