![ModelFit Hero](assets/hero.jpg)

<div align="center">

<img src="assets/logo.jpg" width="84" alt="ModelFit Logo" />

# ModelFit — "Will It Run on My PC?"

**Hugging Face Hardware Compatibility, Reverse Search Recommender, Fine-Tuning (LoRA/QLoRA) VRAM Calculator, Multi-GPU Cluster Planner, Local Benchmarks & Chrome Extension (`v0.3.0`)**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20ModelFit-22c55e?style=for-the-badge&logo=googlechrome&logoColor=white)](https://royal5493.github.io/modelfit/)
[![Version: 0.3.1](https://img.shields.io/badge/Release-v0.3.1%20(Phase%203)-a855f7.svg)](#roadmap)
[![License: MIT](https://img.shields.io/badge/License-MIT-violet.svg)](LICENSE)
[![React + Vite](https://img.shields.io/badge/Web-React%2018%20%2B%20Vite%20%2B%20Tailwind-38bdf8.svg)](#quick-start)
[![Python CLI](https://img.shields.io/badge/CLI-Python%203.10%2B%20(Zero%20Deps)-f59e0b.svg)](#cli-companion)
[![Chrome Extension](https://img.shields.io/badge/Extension-Manifest%20V3%20(Chrome%20%2F%20Edge)-10b981.svg)](#chrome--edge-browser-extension)
[![GPUs Supported](https://img.shields.io/badge/Hardware-63%20GPUs%20%26%20Apple%20Silicon-ffd21e.svg)](#features)

</div>

---

<details>
<summary><strong>🐣 New to GitHub &amp; Local AI? Simple Beginner Guide (Click to expand)</strong></summary>

<br />

**What does ModelFit do?**
Normally, AI chatbots like ChatGPT run on giant cloud servers. **Local AI** lets you run private, free AI models directly on *your own* Windows PC, Mac, or Linux computer — even offline! ModelFit tells you **before** you download a huge file whether your computer can run it smoothly.

**How to find your graphics card (GPU) in 5 seconds:**
- **Windows:** Press `Ctrl + Shift + Esc` → click **Performance** → click **GPU**. Your GPU name is in the top-right corner, and **Dedicated GPU memory** is your VRAM.
- **Mac:** Click the **Apple menu ()** in the top-left → **About This Mac**. Look at **Chip** (e.g., Apple M3) and **Memory** (e.g., 16 GB).
- **No dedicated GPU?** No problem! In ModelFit, click **Custom** and slide VRAM to **0 GB** — it will show which smaller AI models still run on your regular CPU + RAM.

**Plain-English Glossary (Zero Jargon):**
- **VRAM vs. RAM:** VRAM is your graphics card's ultra-fast desk. System RAM is the bigger filing cabinet across the room. When an AI fits in VRAM, it runs **5–15× faster**.
- **What is `Q4_K_M` vs. `FP16`?** `FP16` is the huge uncompressed original AI. `Q4_K_M` is a smart compressed version (~70% smaller) that runs **3× faster** with almost identical quality — the sweet spot for almost every home PC.
- **What is `tok/s` (tokens per second)?** 1 token is about ¾ of a word. **15+ tok/s** is faster than human reading speed, **40+ tok/s** feels instant, and under **5 tok/s** feels slow.
- **What do the colors mean?** 🟢 **Green** = Runs fast on your GPU · 🟡 **Yellow** = Tight fit or split between GPU and RAM · 🔴 **Red** = Too big for your PC (try a smaller model or click **Best for My PC**).

**Easiest way to run an AI model once ModelFit says Green:**
1. Download the free **[Ollama](https://ollama.com)** app and install it like any normal program.
2. In ModelFit, click **Copy** next to the `ollama run ...` command.
3. Open your terminal (Windows: search **PowerShell** · Mac: search **Terminal**), paste the command, and press **Enter**!

</details>

---

## Why ModelFit?

Downloading a 20 GB–45 GB model only to hit `CUDA out of memory` (or 1.2 tok/s CPU swapping) wastes time and bandwidth. **ModelFit v0.3.0** inspects any Hugging Face model's real `config.json` in real time, accounts for **Grouped-Query Attention (GQA)**, **DeepSeek MLA**, **Mixture-of-Experts (MoE)** active parameters, **exact GPU/RAM layer splits**, **LoRA/QLoRA training overhead**, and **multi-GPU interconnect scaling**, and answers every local AI hardware question in milliseconds:

- **Will it fit for inference?** Glowing **Green / Yellow / Red** compatibility matrix across `FP16`, `Q8_0`, `Q6_K`, `Q4_K_M`, and `Q3_K_M` with exact `gpuLayers / totalLayers` split and DDR5 hybrid offload `tok/s`.
- **What are the best models for my PC?** Reverse Search ranks **28+ popular local LLMs** across `Coding`, `Reasoning`, `Chat`, `Vision`, `MoE`, and `Lightweight`.
- **Can I Fine-Tune / QLoRA it? (New in v0.3.0!)** Research-backed stacked VRAM breakdown (**Weights + Gradients + Optimizer + Activations + CUDA**) across Full BF16, LoRA, and QLoRA (4-bit NF4), with Gradient Checkpointing toggle (~80% activation reduction) and 1-click **Unsloth**, **TRL**, and **Axolotl** recipes.
- **How does it scale on Multi-GPU or Mac Studio Clusters? (New in v0.3.0!)** Plan `1× / 2× / 4× / 8×` discrete GPU arrays (**NVLink ~92%** vs **PCIe ~78%**) or Apple Mac Studio Thunderbolt clusters with exact `vllm --tensor-parallel-size` and `llama-server --tensor-split` commands.
- **How fast is my actual PC? (New in v0.3.0!)** Run `python cli/modelfit_cli.py bench` to export `modelfit_benchmark.json` and compare your real machine side-by-side against **18+ community benchmarks** in the Web UI.
- **Live Hugging Face Badges (New in v0.3.0!):** Load our Manifest V3 Chrome/Edge extension to inject an Apple Liquid Glass compatibility pill directly onto `huggingface.co` model pages.

---

## Features

- **5-Mode Cosmic Liquid Glass Web App:**
  1. **Model Checker:** Live Hugging Face `config.json` lookup + 28 verified presets, 63-GPU database, GQA/MLA KV-cache, exact GPU layer split, and 1-click run commands (`ollama`, `llama.cpp`, `vLLM`, `transformers`).
  2. **Best for My PC (Reverse Search):** Category filters, VRAM usage bars, Full GPU vs Hybrid Offload badges, and 1-click inspect.
  3. **Fine-Tune (LoRA / QLoRA):** Method selector (`QLoRA 4-bit NF4`, `LoRA BF16`, `Full BF16`), Optimizer (`8-bit Paged AdamW`, `AdamW FP32`, `SGD/Lion`), LoRA Rank (`r=8..128`), Target Modules (`q/v` vs `all-linear`), Micro Batch Size (`1–16`), Sequence Length (`512–16384`), Gradient Checkpointing toggle, and copyable **Unsloth / TRL / Axolotl** snippets.
  4. **Multi-GPU & Cluster Planner:** `1× / 2× / 4× / 8×` GPUs with NVLink vs PCIe scaling efficiency, Apple Mac Studio clusters, per-GPU shard allocation bars, and exact `vllm` / `llama-server` / `MLX Distributed` launch commands.
  5. **Crowdsourced Benchmarks:** 18+ realistic community reference benchmarks across RTX 3090/4060/4090/5090, RX 7900 XTX, and Apple M2/M3/M4 chips, with search/filter and **Import Local Benchmark JSON** side-by-side comparison.
- **Zero-Dependency Python CLI (`cli/modelfit_cli.py`):** Auto-detects local GPU, VRAM, and System RAM on Windows, macOS (Apple Silicon), and Linux. Includes `recommend`, `bench` (exports `modelfit_benchmark.json`), and `--open` browser handoff.
- **Chrome / Edge Manifest V3 Extension (`extension/`):** Injects `⚡ Fits RTX 5050 · Q4_K_M (5.9 GB · ~58 tok/s)` pills directly onto Hugging Face model pages.

---

## System Architecture

```mermaid
flowchart LR
    U[User Input<br/>Web UI / CLI / Chrome Extension] --> HF[Live Hugging Face Fetcher<br/>+ 28-Model Catalog]
    H[63-GPU Database<br/>Single / Multi-GPU / Mac Studio] --> ENG
    HF -->|Layers, Hidden, GQA, MoE| ENG[ModelFit Engine v0.3<br/>Inference + LoRA/QLoRA + Cluster TP]
    ENG --> MAT[Inference Matrix &<br/>Reverse Search]
    ENG --> FT[Fine-Tune VRAM Breakdown<br/>Unsloth / TRL / Axolotl]
    ENG --> CL[Multi-GPU Cluster Planner<br/>vLLM TP / llama-server Split]
    CLI[modelfit bench CLI] -->|modelfit_benchmark.json| BM[Benchmarks Comparison UI]
```

---

## Quick Start

### Web App (React + Vite + TypeScript + Tailwind)

```bash
# 1. Install dependencies
npm install

# 2. Launch local dev server
npm run dev

# 3. Production build
npm run build
```

Direct deep-link query parameters:
- `/?model=Qwen/Qwen2.5-Coder-32B-Instruct&vram=24&ram=64&context=16384`
- `/?mode=reverse&vram=16&ram=32`
- `/?mode=finetune` | `/?mode=cluster` | `/?mode=benchmarks`

### CLI Companion (Windows / macOS / Linux)

Runs directly with Python 3.10+ standard library (zero external dependencies):

```bash
# NEW in v0.3.0: Run local memory-bandwidth & token throughput benchmark -> modelfit_benchmark.json
python cli/modelfit_cli.py bench

# Reverse Search: Rank the best models for THIS PC
python cli/modelfit_cli.py recommend --category coding --context 8192

# Auto-detect local GPU/VRAM/RAM and evaluate any Hugging Face model
python cli/modelfit_cli.py Qwen/Qwen2.5-7B-Instruct

# Evaluate a 32B reasoning model and open the Web UI with your local specs
python cli/modelfit_cli.py deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --context 32768 --open

# Optional: Install globally as the `modelfit` command
pip install -e ./cli
modelfit bench
```

### Chrome / Edge Browser Extension

Load the Manifest V3 extension in 30 seconds:

1. Open `chrome://extensions` (or `edge://extensions`).
2. Toggle **Developer mode** on (top-right).
3. Click **Load unpacked** and select the [`extension/`](extension/) directory.
4. Click the **ModelFit** toolbar icon to pick your GPU preset (or custom VRAM/RAM) and save.
5. Visit any Hugging Face model page (e.g. `https://huggingface.co/Qwen/Qwen2.5-7B-Instruct`) to see the live Liquid Glass compatibility pill right next to the model title!

See [`extension/README.md`](extension/README.md) for details.

---

## Roadmap

### Phase 1 — MVP (`v0.1.0`)
- [x] Live Hugging Face `config.json` fetcher & GQA/MoE parameter estimator
- [x] Pre-loaded trending models & 63-chip GPU / Apple Silicon database
- [x] VRAM + GQA/MLA KV-Cache + MoE-aware tokens/sec matrix (`FP16` to `Q3_K_M`)
- [x] 1-click run commands (`ollama`, `llama.cpp`, `vLLM`, `transformers`)
- [x] Zero-dependency cross-platform Python CLI (`cli/modelfit_cli.py`)

### Phase 2 — Reverse Search, Hybrid Offload & CLI Recommender (`v0.2.0`)
- [x] **Reverse Search ("Best Models for My PC")** with category filters (`Coding`, `Reasoning`, `Chat`, `Vision`, `MoE`, `Lightweight`), VRAM bars, and 1-click inspect
- [x] Expanded **28-model verified catalog** (Qwen 2.5/Coder/VL/3, DeepSeek-R1 7B–671B, Llama 3.1–3.3/Vision, Gemma 3, Phi-4, Mistral/Mixtral)
- [x] **Exact GPU layer split** (`gpuLayers / totalLayers`) and realistic **DDR5 + PCIe hybrid offload bandwidth** speed modeling
- [x] Upgraded Python CLI with `recommend` subcommand, `--open` browser handoff, and URL query parameter hydration

### Phase 3 — Multi-GPU Clusters, Fine-Tuning Calculator, Benchmarks & Browser Extension (`v0.3.0` — Current Release)
- [x] **Multi-GPU & Mac Studio Cluster Planner** (`1× / 2× / 4× / 8×` GPUs, NVLink vs PCIe scaling efficiency, pooled VRAM & exact `vllm` / `llama-server` / `MLX` commands)
- [x] **Fine-Tuning, LoRA & QLoRA VRAM Calculator** (Full BF16, LoRA, QLoRA NF4, 8-bit/FP32 AdamW & SGD/Lion, rank, target modules, gradient checkpointing toggle, stacked VRAM bar & Unsloth/TRL/Axolotl snippets)
- [x] **Crowdsourced Local Benchmarks** (`modelfit bench` CLI exporting `modelfit_benchmark.json` + Web UI Benchmarks tab with 18+ community entries & JSON import)
- [x] **Chrome / Edge Manifest V3 Browser Extension** (`extension/`) injecting live Apple Liquid Glass compatibility pills directly onto `huggingface.co` model pages

---

## License

MIT © 2026 ModelFit Contributors. See [LICENSE](LICENSE).
