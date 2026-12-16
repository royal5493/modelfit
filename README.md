![ModelFit Hero](assets/hero.jpg)

<div align="center">

# ModelFit — "Will It Run on My PC?"

**Instant Hugging Face LLM Hardware Compatibility, GQA KV-Cache, MoE Speed Estimator & Local AI CLI**

[![License: MIT](https://img.shields.io/badge/License-MIT-violet.svg)](LICENSE)
[![React + Vite](https://img.shields.io/badge/Web-React%2018%20%2B%20Vite%20%2B%20Tailwind-38bdf8.svg)](#quick-start)
[![Python CLI](https://img.shields.io/badge/CLI-Python%203.10%2B%20(Zero%20Deps)-f59e0b.svg)](#cli-companion)
[![GPUs Supported](https://img.shields.io/badge/Hardware-63%20GPUs%20%26%20Apple%20Silicon-10b981.svg)](#features)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Live%20config.json-ffd21e.svg)](#features)

</div>

---

## Why ModelFit?

Downloading a 20 GB–45 GB model only to hit `CUDA out of memory` (or 1.2 tok/s CPU swapping) wastes time and bandwidth. **ModelFit** inspects any Hugging Face model's real `config.json` in real time, accounts for **Grouped-Query Attention (GQA)**, **DeepSeek MLA**, and **Mixture-of-Experts (MoE)** active parameters, and tells you in milliseconds:

- **Will it fit?** Glowing **Green / Yellow / Red** compatibility matrix across `FP16`, `Q8_0`, `Q6_K`, `Q4_K_M`, and `Q3_K_M`.
- **How fast will it run?** Memory-bandwidth-based tokens/sec estimate using **active parameters** (so MoE models like `Qwen3-30B-A3B` and `Mixtral-8x7B` reflect their true blazing speed!).
- **How do I launch it?** 1-click copyable commands for `ollama`, `llama.cpp`, `vLLM`, and Hugging Face `transformers`.

---

## Features

- **Live Hugging Face Lookup:** Paste any repo ID or URL (e.g. `Qwen/Qwen2.5-7B-Instruct`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`) to fetch `https://huggingface.co/<id>/resolve/main/config.json` and parse `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `vocab_size`, `intermediate_size`, `max_position_embeddings`, and MoE fields.
- **14 Pre-Loaded Trending Models:** 1-click access to Qwen 2.5, Qwen3 MoE, Llama 3.1/3.3, DeepSeek-R1 (14B / 32B / 671B), Gemma 3, Phi-4, Mistral 7B, and Mixtral 8x7B (even if a repo is gated).
- **63-Chip Hardware Database:** NVIDIA RTX 30 / 40 / 50 series (Desktop & Laptop), RTX 6000 Ada / L40S / A100 / H100, AMD Radeon RX 7000 / 9000, Apple M1 / M2 / M3 / M4 (Base / Pro / Max / Ultra unified memory), plus Multi-GPU (`1x / 2x / 4x`) and Custom VRAM/RAM sliders.
- **Zero-Dependency Python CLI (`cli/modelfit_cli.py`):** Auto-detects your local GPU, VRAM, and System RAM on Windows, macOS, and Linux right in the terminal.
- **Liquid Glass Transparent UI:** Cosmic obsidian-to-violet-amber mesh with translucent frosted glass surfaces and specular edge highlights.

---

## System Architecture

```mermaid
flowchart LR
    U[User Input<br/>HF Repo ID / URL or Preset] --> HF[Live Hugging Face Fetcher<br/>config.json Parser]
    H[Hardware Picker / Local CLI<br/>63 GPUs, Apple Silicon, Custom] --> ENG
    HF -->|Layers, Hidden, GQA, MoE| ENG[ModelFit Engine<br/>Weights + KV Cache + Overhead]
    ENG --> MAT[Compatibility Matrix<br/>FP16 / Q8_0 / Q6_K / Q4_K_M / Q3_K_M]
    ENG --> SPD[MoE-Aware Speed Estimator<br/>VRAM BW + Offload Penalty]
    MAT --> CMD[1-Click Run Commands<br/>Ollama / llama.cpp / vLLM / Transformers]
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

### 2. MoE-Aware Decode Speed (tokens/sec)
Autoregressive decoding is memory-bandwidth bound:
$$\text{tok/s} \approx \dfrac{\text{BW}_{\text{effective}}}{\text{Bytes}_{\text{active\_weights}} + 0.35 \times \text{Bytes}_{\text{KV}}}$$
When layers spill into System RAM (partial offload), ModelFit blends GPU VRAM bandwidth with DDR5 System RAM bandwidth proportionally to the offloaded layer fraction.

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

### CLI Companion (Windows / macOS / Linux)

No `pip install` required — runs directly with Python 3.10+ standard library:

```bash
# Auto-detect your local GPU/VRAM/RAM and evaluate Qwen 2.5 7B
python cli/modelfit_cli.py Qwen/Qwen2.5-7B-Instruct

# Evaluate a 32B reasoning model at 32K context
python cli/modelfit_cli.py deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --context 32768

# Override hardware manually or output JSON
python cli/modelfit_cli.py mistralai/Mixtral-8x7B-Instruct-v0.1 --vram 24 --ram 64 --json

# Optional: Install globally as the `modelfit` command
pip install -e ./cli
modelfit meta-llama/Llama-3.1-8B-Instruct
```

---

## Roadmap

### Phase 1 — MVP (Current Release)
- [x] Live Hugging Face `config.json` fetcher & GQA/MoE parameter estimator
- [x] 14 pre-loaded trending models & 63-chip GPU / Apple Silicon database
- [x] VRAM + GQA/MLA KV-Cache + MoE-aware tokens/sec matrix (`FP16` to `Q3_K_M`)
- [x] 1-click run commands (`ollama`, `llama.cpp`, `vLLM`, `transformers`)
- [x] Zero-dependency cross-platform Python CLI (`cli/modelfit_cli.py`)

### Phase 2 — Ecosystem & Deep Inspection
- [ ] Direct `safetensors` index (`model.safetensors.index.json`) & GGUF file header inspection for exact byte sizes
- [ ] Hugging Face token support (optional client-side header) for gated repos (`meta-llama/*`, `google/gemma-*`)
- [ ] Multi-user batch concurrency & throughput planner for vLLM / TGI serving
- [ ] Shareable hardware + model permalink URLs & embeddable GitHub/HF model-card badges

### Phase 3 — Community Benchmarks & Browser Extension
- [ ] Real-world crowdsourced tok/s benchmark calibration per GPU + runtime
- [ ] Chrome / Firefox extension injecting a live **"Will It Run on My PC?"** pill directly onto `huggingface.co` model pages
- [ ] Local agentic auto-downloader & 1-click launcher for Ollama / LM Studio / llama.cpp

---

## License

MIT © 2026 ModelFit Contributors. See [LICENSE](LICENSE).
