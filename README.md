![ModelFit Hero](assets/hero.jpg)

<div align="center">

# ModelFit — "Will It Run on My PC?"

**Instant Hugging Face LLM Hardware Compatibility, Reverse Search Recommender, Exact GPU Layer Split & Local AI CLI (`v0.2.0`)**

[![Version: 0.2.0](https://img.shields.io/badge/Release-v0.2.0%20(Phase%202)-a855f7.svg)](#roadmap)
[![License: MIT](https://img.shields.io/badge/License-MIT-violet.svg)](LICENSE)
[![React + Vite](https://img.shields.io/badge/Web-React%2018%20%2B%20Vite%20%2B%20Tailwind-38bdf8.svg)](#quick-start)
[![Python CLI](https://img.shields.io/badge/CLI-Python%203.10%2B%20(Zero%20Deps)-f59e0b.svg)](#cli-companion)
[![GPUs Supported](https://img.shields.io/badge/Hardware-63%20GPUs%20%26%20Apple%20Silicon-10b981.svg)](#features)
[![Models](https://img.shields.io/badge/Models-28%20Verified%20%2B%20Live%20HF-ffd21e.svg)](#features)

</div>

---

## Why ModelFit?

Downloading a 20 GB–45 GB model only to hit `CUDA out of memory` (or 1.2 tok/s CPU swapping) wastes time and bandwidth. **ModelFit** inspects any Hugging Face model's real `config.json` in real time, accounts for **Grouped-Query Attention (GQA)**, **DeepSeek MLA**, **Mixture-of-Experts (MoE)** active parameters, and **exact GPU/RAM layer splits**, and tells you in milliseconds:

- **What are the best models for my PC? (New in v0.2.0!)** Reverse Search ranks **28+ popular local LLMs** across `Coding`, `Reasoning`, `Chat`, `Vision`, `MoE`, and `Lightweight` for your exact GPU + System RAM.
- **Will it fit?** Glowing **Green / Yellow / Red** compatibility matrix across `FP16`, `Q8_0`, `Q6_K`, `Q4_K_M`, and `Q3_K_M`.
- **How many GPU layers & how fast?** Exact `gpuLayers / totalLayers` split and bandwidth-based tokens/sec modeling for both Full GPU and Hybrid DDR5+VRAM offload (e.g., `28/40 layers on GPU · ~14.2 tok/s`).
- **How do I launch it?** 1-click copyable commands for `ollama`, `llama.cpp` (with exact `--n-gpu-layers`), `vLLM`, and Hugging Face `transformers`.

---

## Features

- **Reverse Search — "Best Models for My PC":** Switch between **Model Checker** and **Best Models for My PC** in the header. Filter by category (`All`, `Coding`, `Reasoning`, `Chat`, `Vision`, `MoE`, `Lightweight`), context length, and KV cache dtype to see ranked cards with optimal quantization, Full GPU vs Hybrid Offload badges, layer split, estimated `tok/s`, VRAM usage bars, and 1-click **Inspect / Get Run Command**.
- **28 Pre-Loaded Popular Models + Live HF Lookup:** 1-click verified configs for Qwen 2.5 (7B–72B), Qwen 2.5 Coder (7B/14B/32B), Qwen3 (8B & 30B-A3B MoE), Qwen 2.5 VL 7B, DeepSeek-R1 (7B/14B/32B/70B/671B), Llama 3.1/3.2/3.3 (3B/8B/11B Vision/70B), Gemma 3 (4B/12B/27B), Phi-4 (Mini 3.8B & 14B), Mistral 7B / Ministral 8B / Mistral Small 24B, and Mixtral 8x7B — plus live `config.json` fetching for any Hugging Face repo.
- **Exact GPU Layer Split & Hybrid DDR5 Offload Modeling:** When a model exceeds VRAM but fits in `VRAM + System RAM`, ModelFit computes the exact GPU layer count (`gpuLayers / totalLayers`) and blends GPU VRAM bandwidth with DDR5 RAM bandwidth (~60 GB/s) plus PCIe sync overhead.
- **63-Chip Hardware Database:** NVIDIA RTX 30 / 40 / 50 series (Desktop & Laptop), RTX 6000 Ada / L40S / A100 / H100, AMD Radeon RX 7000 / 9000, Apple M1 / M2 / M3 / M4 (Base / Pro / Max / Ultra unified memory), plus Multi-GPU (`1x / 2x / 4x`) and Custom VRAM/RAM sliders.
- **Upgraded Zero-Dependency Python CLI (`cli/modelfit_cli.py`):** Auto-detects your local GPU, VRAM, and System RAM on Windows, macOS, and Linux. Includes `recommend` subcommand (`--category`, `--context`, `--gpu-only`) and `--open` to launch the Web UI pre-filled with URL query params (`?model=...&vram=...&ram=...`).
- **Liquid Glass Transparent UI:** Cosmic obsidian-to-violet-amber mesh with translucent frosted glass surfaces and specular edge highlights.

---

## System Architecture

```mermaid
flowchart LR
    U[User Input<br/>HF Repo ID / URL or Reverse Search] --> HF[Live Hugging Face Fetcher<br/>+ 28-Model Categorized Catalog]
    H[Hardware Picker / Local CLI<br/>63 GPUs, Apple Silicon, Custom] --> ENG
    HF -->|Layers, Hidden, GQA, MoE| ENG[ModelFit Engine v0.2<br/>Weights + KV Cache + Layer Split]
    ENG --> MAT[Compatibility Matrix<br/>FP16 / Q8_0 / Q6_K / Q4_K_M / Q3_K_M]
    ENG --> REV[Reverse Search Ranker<br/>Best Models for My PC]
    ENG --> SPD[Bandwidth Speed Estimator<br/>VRAM BW + DDR5 Offload + PCIe]
    MAT --> CMD[1-Click Run Commands<br/>Ollama / llama.cpp / vLLM / Transformers]
    REV --> CMD
    SPD --> CMD
```

---

## VRAM & Speed Formulas

### 1. Total Memory Footprint
$$\text{VRAM}_{\text{total}} = \text{VRAM}_{\text{weights}} + \text{VRAM}_{\text{KV}} + \text{VRAM}_{\text{overhead}}$$

- **Model Weights:** $\text{VRAM}_{\text{weights}} = \dfrac{P_{\text{total}} \times \text{bpw}}{8 \times 1024^3}$ (with effective bits-per-weight: `FP16=16.0`, `Q8_0=8.5`, `Q6_K=6.56`, `Q4_K_M=4.85`, `Q3_K_M=3.89`)
- **GQA-Aware KV Cache:**
  $$\text{VRAM}_{\text{KV}} = \dfrac{2 \times L \times n_{\text{kv\_heads}} \times d_{\text{head}} \times C \times b_{\text{kv}}}{1024^3}$$
  *(Automatically switches to compressed MLA formula when `kv_lora_rank` is present, e.g. DeepSeek-V3 / R1!)*
- **Runtime Overhead:** Base CUDA/Metal context (`0.5 GB`) + scaled compute/activation buffers.

### 2. Exact GPU Layer Split & Hybrid Offload Speed
When a model overflows VRAM into System RAM:
$$L_{\text{GPU}} = \left\lfloor \dfrac{\text{VRAM}_{\text{usable}} - \text{VRAM}_{\text{overhead}}}{(\text{VRAM}_{\text{weights}} + \text{VRAM}_{\text{KV}}) / L} \right\rfloor$$

Autoregressive decode time per token blends GPU VRAM bandwidth and DDR5 System RAM bandwidth proportionally to the layer split, plus PCIe activation handoff overhead:
$$t_{\text{tok}} = \dfrac{f_{\text{GPU}} \cdot B_{\text{active}}}{\text{BW}_{\text{GPU,eff}}} + \dfrac{(1 - f_{\text{GPU}}) \cdot B_{\text{active}}}{\text{BW}_{\text{DDR5,eff}}} + t_{\text{PCIe}}$$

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

You can also link directly to pre-filled configurations via URL query parameters:
- `/?model=Qwen/Qwen2.5-Coder-32B-Instruct&vram=24&ram=64&context=16384`
- `/?mode=reverse&vram=16&ram=32`

### CLI Companion (Windows / macOS / Linux)

No `pip install` required — runs directly with Python 3.10+ standard library:

```bash
# NEW in v0.2.0: Reverse Search — rank the best models for THIS PC
python cli/modelfit_cli.py recommend
python cli/modelfit_cli.py recommend --category coding --context 8192

# Auto-detect your local GPU/VRAM/RAM and evaluate any Hugging Face model
python cli/modelfit_cli.py Qwen/Qwen2.5-7B-Instruct

# Evaluate a 32B reasoning model and open the Web UI with your local specs
python cli/modelfit_cli.py deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --context 32768 --open

# Override hardware manually or output JSON
python cli/modelfit_cli.py mistralai/Mixtral-8x7B-Instruct-v0.1 --vram 24 --ram 64 --json

# Optional: Install globally as the `modelfit` command
pip install -e ./cli
modelfit recommend --category reasoning
```

---

## Roadmap

### Phase 1 — MVP (`v0.1.0`)
- [x] Live Hugging Face `config.json` fetcher & GQA/MoE parameter estimator
- [x] Pre-loaded trending models & 63-chip GPU / Apple Silicon database
- [x] VRAM + GQA/MLA KV-Cache + MoE-aware tokens/sec matrix (`FP16` to `Q3_K_M`)
- [x] 1-click run commands (`ollama`, `llama.cpp`, `vLLM`, `transformers`)
- [x] Zero-dependency cross-platform Python CLI (`cli/modelfit_cli.py`)

### Phase 2 — Reverse Search, Hybrid Offload & CLI Recommender (`v0.2.0` — Current Release)
- [x] **Reverse Search ("Best Models for My PC")** with category filters (`Coding`, `Reasoning`, `Chat`, `Vision`, `MoE`, `Lightweight`), VRAM bars, and 1-click inspect
- [x] Expanded **28-model verified catalog** (Qwen 2.5/Coder/VL/3, DeepSeek-R1 7B–671B, Llama 3.1–3.3/Vision, Gemma 3, Phi-4, Mistral/Mixtral)
- [x] **Exact GPU layer split** (`gpuLayers / totalLayers`) and realistic **DDR5 + PCIe hybrid offload bandwidth** speed modeling
- [x] Upgraded Python CLI with `recommend` subcommand, `--open` browser handoff, and URL query parameter hydration (`?model=...&vram=...&ram=...`)

### Phase 3 — Community Benchmarks & Browser Extension
- [ ] Direct `safetensors` index (`model.safetensors.index.json`) & GGUF header inspection for exact byte sizes
- [ ] Real-world crowdsourced tok/s benchmark calibration per GPU + runtime
- [ ] Chrome / Firefox extension injecting a live **"Will It Run on My PC?"** pill directly onto `huggingface.co` model pages
- [ ] Local agentic auto-downloader & 1-click launcher for Ollama / LM Studio / llama.cpp

---

## License

MIT © 2026 ModelFit Contributors. See [LICENSE](LICENSE).
