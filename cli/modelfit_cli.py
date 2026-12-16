#!/usr/bin/env python3
"""
ModelFit CLI — "Will It Run on My PC?"
Detects local GPU, VRAM, and System RAM (Windows / macOS / Linux),
fetches Hugging Face config.json (or uses built-in presets), and computes
GQA-aware KV-Cache, VRAM fit matrix, MoE-aware tokens/sec, and run commands.

Zero external dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

BYTES_PER_GIB = 1024 ** 3
SYSTEM_RAM_BANDWIDTH_GB_S = 52.0

QUANT_SPECS = [
    ("FP16", 16.0, "Lossless full precision"),
    ("Q8_0", 8.5, "Near-lossless 8-bit"),
    ("Q6_K", 6.56, "High quality 6-bit"),
    ("Q4_K_M", 4.85, "Sweet spot 4-bit"),
    ("Q3_K_M", 3.89, "Compact 3-bit fallback"),
]

# Known GPU bandwidth lookup table (GB/s) for accurate tok/s estimation
GPU_BANDWIDTH_HINTS: List[Tuple[str, float]] = [
    ("5090 laptop", 896),
    ("5090", 1792),
    ("5080 laptop", 896),
    ("5080", 960),
    ("5070 ti", 896),
    ("5070", 672),
    ("5060", 448),
    ("5050 laptop", 384),
    ("5050", 320),
    ("4090 laptop", 576),
    ("4090", 1008),
    ("4080 super", 736),
    ("4080 laptop", 432),
    ("4080", 717),
    ("4070 ti super", 672),
    ("4070 ti", 504),
    ("4070 super", 504),
    ("4070 laptop", 256),
    ("4070", 504),
    ("4060 ti", 288),
    ("4060 laptop", 256),
    ("4060", 272),
    ("3090 ti", 1008),
    ("3090", 936),
    ("3080 ti", 912),
    ("3080", 760),
    ("3070 ti", 608),
    ("3070", 448),
    ("3060", 360),
    ("h100", 3350),
    ("a100", 2039),
    ("l40s", 864),
    ("6000 ada", 960),
    ("9070", 640),
    ("7900 xtx", 960),
    ("7900 xt", 800),
    ("7800 xt", 624),
    ("7700 xt", 432),
    ("m4 max", 546),
    ("m4 pro", 273),
    ("m4", 120),
    ("m3 ultra", 819),
    ("m3 max", 400),
    ("m3 pro", 150),
    ("m3", 100),
    ("m2 ultra", 800),
    ("m2 max", 400),
    ("m2 pro", 200),
    ("m2", 100),
    ("m1 ultra", 800),
    ("m1 max", 400),
    ("m1 pro", 200),
    ("m1", 68),
]


@dataclass
class HardwareInfo:
    gpu_name: str
    vram_gb: float
    system_ram_gb: float
    bandwidth_gb_s: float
    unified_memory: bool = False
    usable_ratio: float = 0.96
    gpu_count: int = 1


@dataclass
class ModelConfig:
    repo_id: str
    name: str
    total_params_b: float
    active_params_b: float
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    num_local_experts: Optional[int] = None
    num_experts_per_tok: Optional[int] = None
    kv_lora_rank: Optional[int] = None
    qk_rope_head_dim: Optional[int] = None
    ollama_tag: Optional[str] = None
    source: str = "preset"


PRESET_MODELS: Dict[str, ModelConfig] = {
    "Qwen/Qwen2.5-7B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        name="Qwen 2.5 7B Instruct",
        total_params_b=7.61,
        active_params_b=7.61,
        hidden_size=3584,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=131072,
        ollama_tag="qwen2.5:7b",
    ),
    "meta-llama/Llama-3.1-8B-Instruct": ModelConfig(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        name="Llama 3.1 8B Instruct",
        total_params_b=8.03,
        active_params_b=8.03,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        ollama_tag="llama3.1:8b",
    ),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": ModelConfig(
        repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        name="DeepSeek-R1 Distill Qwen 32B",
        total_params_b=32.76,
        active_params_b=32.76,
        hidden_size=5120,
        num_hidden_layers=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        ollama_tag="deepseek-r1:32b",
    ),
    "mistralai/Mistral-7B-Instruct-v0.3": ModelConfig(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        name="Mistral 7B Instruct v0.3",
        total_params_b=7.25,
        active_params_b=7.25,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        ollama_tag="mistral:7b",
    ),
    "mistralai/Mixtral-8x7B-Instruct-v0.1": ModelConfig(
        repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
        name="Mixtral 8x7B Instruct (MoE)",
        total_params_b=46.7,
        active_params_b=12.9,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        num_local_experts=8,
        num_experts_per_tok=2,
        ollama_tag="mixtral:8x7b",
    ),
    "Qwen/Qwen3-30B-A3B": ModelConfig(
        repo_id="Qwen/Qwen3-30B-A3B",
        name="Qwen3 30B-A3B (MoE)",
        total_params_b=30.5,
        active_params_b=3.3,
        hidden_size=2048,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=131072,
        num_local_experts=128,
        num_experts_per_tok=8,
        ollama_tag="qwen3:30b-a3b",
    ),
    "meta-llama/Llama-3.3-70B-Instruct": ModelConfig(
        repo_id="meta-llama/Llama-3.3-70B-Instruct",
        name="Llama 3.3 70B Instruct",
        total_params_b=70.55,
        active_params_b=70.55,
        hidden_size=8192,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        ollama_tag="llama3.3:70b",
    ),
    "deepseek-ai/DeepSeek-R1": ModelConfig(
        repo_id="deepseek-ai/DeepSeek-R1",
        name="DeepSeek-R1 671B (MoE)",
        total_params_b=671.0,
        active_params_b=37.0,
        hidden_size=7168,
        num_hidden_layers=61,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=128,
        max_position_embeddings=163840,
        num_local_experts=256,
        num_experts_per_tok=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        ollama_tag="deepseek-r1:671b",
    ),
}


def run_cmd(cmd: List[str], timeout: float = 4.0) -> Optional[str]:
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, timeout=timeout, text=True
        )
        return out.strip()
    except Exception:
        return None


def guess_bandwidth(gpu_name: str, vram_gb: float, unified: bool = False) -> float:
    low = gpu_name.lower()
    for needle, bw in GPU_BANDWIDTH_HINTS:
        if needle in low:
            return float(bw)
    if unified:
        return 200.0 if vram_gb >= 24 else 100.0
    if vram_gb >= 24:
        return 900.0
    if vram_gb >= 16:
        return 600.0
    if vram_gb >= 12:
        return 450.0
    return 280.0


def detect_system_ram_gb() -> float:
    system = platform.system()
    if system == "Windows":
        out = run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ]
        )
        if out and out.isdigit():
            return round(int(out) / BYTES_PER_GIB, 1)
    elif system == "Darwin":
        out = run_cmd(["sysctl", "-n", "hw.memsize"])
        if out and out.isdigit():
            return round(int(out) / BYTES_PER_GIB, 1)
    elif system == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 * 1024), 1)
        except Exception:
            pass
    return 16.0


def detect_hardware() -> HardwareInfo:
    system = platform.system()
    ram_gb = detect_system_ram_gb()

    # 1. Try NVIDIA GPU via nvidia-smi (Windows / Linux)
    if shutil.which("nvidia-smi"):
        out = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        if out:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if lines:
                first_name, first_mem = [p.strip() for p in lines[0].split(",")[:2]]
                vram_each = round(float(first_mem) / 1024.0, 1)
                count = len(lines)
                bw = guess_bandwidth(first_name, vram_each, unified=False)
                return HardwareInfo(
                    gpu_name=first_name,
                    vram_gb=vram_each,
                    system_ram_gb=ram_gb,
                    bandwidth_gb_s=bw,
                    unified_memory=False,
                    usable_ratio=0.96,
                    gpu_count=count,
                )

    # 2. Apple Silicon unified memory on macOS
    if system == "Darwin":
        brand = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon"
        if "apple" in brand.lower() or platform.machine().lower() == "arm64":
            bw = guess_bandwidth(brand, ram_gb, unified=True)
            return HardwareInfo(
                gpu_name=f"{brand} (Unified Memory)",
                vram_gb=ram_gb,
                system_ram_gb=ram_gb,
                bandwidth_gb_s=bw,
                unified_memory=True,
                usable_ratio=0.75,
                gpu_count=1,
            )

    # 3. Windows WMI / CIM GPU fallback (AMD / Intel / integrated)
    if system == "Windows":
        out = run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM | ConvertTo-Json",
            ]
        )
        if out:
            try:
                data = json.loads(out)
                if isinstance(data, list):
                    data = data[0]
                name = str(data.get("Name") or "Detected GPU")
                adapter_ram = float(data.get("AdapterRAM") or 0)
                vram_gb = round(adapter_ram / BYTES_PER_GIB, 1) if adapter_ram > 0 else 4.0
                bw = guess_bandwidth(name, vram_gb, unified=False)
                return HardwareInfo(
                    gpu_name=name,
                    vram_gb=vram_gb,
                    system_ram_gb=ram_gb,
                    bandwidth_gb_s=bw,
                    unified_memory=False,
                    usable_ratio=0.92,
                    gpu_count=1,
                )
            except Exception:
                pass

    # 4. CPU-only fallback
    return HardwareInfo(
        gpu_name="No Dedicated GPU Detected (CPU / System RAM)",
        vram_gb=0.0,
        system_ram_gb=ram_gb,
        bandwidth_gb_s=SYSTEM_RAM_BANDWIDTH_GB_S,
        unified_memory=False,
        usable_ratio=0.95,
        gpu_count=1,
    )


def parse_repo_id(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"huggingface\.co/([a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+)", s)
    if m:
        return m.group(1).removesuffix(".git")
    return s


def estimate_params_from_config(cfg: Dict[str, Any]) -> Tuple[float, float, Optional[int], Optional[int]]:
    h = int(cfg.get("hidden_size", 4096))
    L = int(cfg.get("num_hidden_layers", 32))
    n_heads = int(cfg.get("num_attention_heads", 32))
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", round(h / max(1, n_heads))))
    V = int(cfg.get("vocab_size", 32000))
    inter = int(cfg.get("intermediate_size", h * 4))
    moe_inter = int(cfg.get("moe_intermediate_size", inter))

    n_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or 1
    )
    k_experts = int(cfg.get("num_experts_per_tok") or (2 if n_experts > 1 else 1))
    n_shared = int(cfg.get("n_shared_experts") or 0)

    tie_emb = bool(cfg.get("tie_word_embeddings", False))
    emb_params = V * h * (1 if tie_emb else 2)
    attn_layer = 2 * h * (n_heads * head_dim) + 2 * h * (n_kv * head_dim)

    if n_experts > 1:
        expert_p = 3 * h * moe_inter
        router_p = h * n_experts
        shared_p = n_shared * 3 * h * moe_inter
        total_mlp = n_experts * expert_p + router_p + shared_p
        active_mlp = k_experts * expert_p + router_p + shared_p
    else:
        total_mlp = 3 * h * inter
        active_mlp = total_mlp

    norm_params = (2 * L + 1) * h
    total = (emb_params + L * (attn_layer + total_mlp) + norm_params) / 1e9
    active = (emb_params + L * (attn_layer + active_mlp) + norm_params) / 1e9
    return (
        round(total, 2),
        round(active, 2),
        n_experts if n_experts > 1 else None,
        k_experts if n_experts > 1 else None,
    )


def resolve_model(model_arg: str, offline: bool = False) -> ModelConfig:
    repo_id = parse_repo_id(model_arg)

    # Case-insensitive preset lookup
    preset_match = None
    for k, v in PRESET_MODELS.items():
        if k.lower() == repo_id.lower() or v.name.lower() == repo_id.lower():
            preset_match = v
            break

    if offline and preset_match:
        return preset_match

    if not offline and "/" in repo_id:
        url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
        req = urllib.request.Request(url, headers={"User-Agent": "ModelFit-CLI/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            cfg = {**raw, **raw["text_config"]} if isinstance(raw.get("text_config"), dict) else raw
            if "hidden_size" in cfg and "num_hidden_layers" in cfg:
                total_b, active_b, n_exp, k_exp = estimate_params_from_config(cfg)
                n_heads = int(cfg.get("num_attention_heads", 32))
                n_kv = int(cfg.get("num_key_value_heads", n_heads))
                head_dim = int(cfg.get("head_dim", round(int(cfg["hidden_size"]) / max(1, n_heads))))
                return ModelConfig(
                    repo_id=repo_id,
                    name=repo_id.split("/")[-1].replace("-", " "),
                    total_params_b=total_b,
                    active_params_b=active_b,
                    hidden_size=int(cfg["hidden_size"]),
                    num_hidden_layers=int(cfg["num_hidden_layers"]),
                    num_attention_heads=n_heads,
                    num_key_value_heads=n_kv,
                    head_dim=head_dim,
                    max_position_embeddings=int(cfg.get("max_position_embeddings", 32768)),
                    num_local_experts=n_exp,
                    num_experts_per_tok=k_exp,
                    kv_lora_rank=cfg.get("kv_lora_rank"),
                    qk_rope_head_dim=cfg.get("qk_rope_head_dim"),
                    ollama_tag=preset_match.ollama_tag if preset_match else None,
                    source="huggingface-live",
                )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            if preset_match:
                return preset_match
            raise RuntimeError(
                f"Failed to fetch config.json from Hugging Face for '{repo_id}'. "
                "The repo may be gated, misspelled, or offline. Use --list-models to see built-in presets."
            )

    if preset_match:
        return preset_match

    raise RuntimeError(
        f"Unknown model '{model_arg}'. Pass a Hugging Face repo ID (e.g. Qwen/Qwen2.5-7B-Instruct) "
        "or use --list-models."
    )


def calculate_kv_cache_gb(model: ModelConfig, context_length: int, kv_dtype: str = "FP16") -> float:
    bpe = 2 if kv_dtype.upper() == "FP16" else 1
    if model.kv_lora_rank and model.kv_lora_rank > 0:
        qk_rope = model.qk_rope_head_dim or 64
        total_bytes = model.num_hidden_layers * (model.kv_lora_rank + qk_rope) * context_length * bpe
        return total_bytes / BYTES_PER_GIB
    total_bytes = (
        2
        * model.num_hidden_layers
        * model.num_key_value_heads
        * model.head_dim
        * context_length
        * bpe
    )
    return total_bytes / BYTES_PER_GIB


def compute_matrix(
    model: ModelConfig,
    hw: HardwareInfo,
    context_length: int,
    kv_dtype: str = "FP16",
) -> List[Dict[str, Any]]:
    eff_gpus = 1 if hw.unified_memory else max(1, hw.gpu_count)
    usable_vram = hw.vram_gb * eff_gpus * hw.usable_ratio
    multi_eff = 1.0 if eff_gpus == 1 else (0.88 if eff_gpus == 2 else 0.80)
    total_bw = hw.bandwidth_gb_s * eff_gpus * multi_eff
    usable_ram_offload = 0.0 if hw.unified_memory else hw.system_ram_gb * 0.72
    kv_gb = calculate_kv_cache_gb(model, context_length, kv_dtype)
    bw_eff = 0.74 if hw.unified_memory else 0.70

    rows: List[Dict[str, Any]] = []
    for q_id, bpw, note in QUANT_SPECS:
        weights_gb = (model.total_params_b * 1e9 * bpw / 8.0) / BYTES_PER_GIB
        overhead_gb = 0.5 + min(2.4, 0.045 * weights_gb + (context_length / 131072.0) * 0.45)
        total_gb = weights_gb + kv_gb + overhead_gb

        active_weight_gb = (model.active_params_b * 1e9 * bpw / 8.0) / BYTES_PER_GIB
        active_read_gb = active_weight_gb + kv_gb * 0.35

        if usable_vram > 0 and total_gb <= usable_vram * 0.90:
            verdict = "FIT"
            color = "green"
            label = "Full GPU Fit"
            tok_s = (total_bw * bw_eff) / max(0.05, active_read_gb)
        elif usable_vram > 0 and total_gb <= usable_vram:
            verdict = "TIGHT"
            color = "yellow"
            label = "Tight VRAM Fit"
            tok_s = ((total_bw * bw_eff) / max(0.05, active_read_gb)) * 0.94
        elif not hw.unified_memory and total_gb <= usable_vram + usable_ram_offload:
            verdict = "OFFLOAD"
            color = "yellow"
            overflow = max(0.0, total_gb - usable_vram)
            offload_pct = min(100, max(5, round((overflow / max(0.1, weights_gb)) * 100)))
            label = f"CPU/RAM Offload ({offload_pct}%)"
            gpu_frac = max(0.0, 1.0 - offload_pct / 100.0) if usable_vram > 0 else 0.0
            ram_frac = 1.0 - gpu_frac
            gpu_t = (active_read_gb * gpu_frac) / max(1.0, total_bw * bw_eff) if gpu_frac > 0 else 0.0
            ram_t = (active_read_gb * ram_frac) / (SYSTEM_RAM_BANDWIDTH_GB_S * 0.65)
            tok_s = 1.0 / max(0.001, gpu_t + ram_t)
        else:
            verdict = "NO_FIT"
            color = "red"
            label = "Out of Memory"
            tok_s = 0.0

        tok_s = min(380.0, tok_s)
        rows.append(
            {
                "quant": q_id,
                "note": note,
                "weights_gb": round(weights_gb, 2),
                "kv_cache_gb": round(kv_gb, 2),
                "overhead_gb": round(overhead_gb, 2),
                "total_vram_gb": round(total_gb, 2),
                "usable_vram_gb": round(usable_vram, 2),
                "est_tok_s": round(tok_s, 1),
                "verdict": verdict,
                "color": color,
                "label": label,
            }
        )
    return rows


def ansi(text: str, code: str, enabled: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if enabled else text


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="modelfit",
        description="ModelFit CLI — Check if any Hugging Face LLM runs on your local GPU/RAM.",
    )
    parser.add_argument(
        "model",
        nargs="?",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Hugging Face repo ID or URL (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "-c",
        "--context",
        type=int,
        default=16384,
        help="Context length in tokens (default: 16384)",
    )
    parser.add_argument(
        "--kv-dtype",
        choices=["FP16", "Q8_0"],
        default="FP16",
        help="KV cache precision (default: FP16)",
    )
    parser.add_argument("--vram", type=float, default=None, help="Override GPU VRAM in GB")
    parser.add_argument("--ram", type=float, default=None, help="Override System RAM in GB")
    parser.add_argument("--bandwidth", type=float, default=None, help="Override GPU bandwidth in GB/s")
    parser.add_argument("--offline", action="store_true", help="Use built-in presets without network")
    parser.add_argument("--list-models", action="store_true", help="List built-in preset models and exit")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    args = parser.parse_args(argv)

    if args.list_models:
        print("Built-in ModelFit Presets:")
        for repo_id, m in PRESET_MODELS.items():
            moe = f" | MoE {m.active_params_b}B active" if m.num_local_experts else ""
            print(f"  - {repo_id:<42} ({m.total_params_b}B{moe})")
        return 0

    hw = detect_hardware()
    if args.vram is not None:
        hw.vram_gb = args.vram
        hw.gpu_name = f"Custom Override ({args.vram} GB VRAM)"
        hw.bandwidth_gb_s = args.bandwidth or guess_bandwidth("", args.vram)
    if args.ram is not None:
        hw.system_ram_gb = args.ram
    if args.bandwidth is not None:
        hw.bandwidth_gb_s = args.bandwidth

    try:
        model = resolve_model(args.model, offline=args.offline)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    matrix = compute_matrix(model, hw, args.context, args.kv_dtype)
    best = (
        next((r for r in matrix if r["verdict"] == "FIT"), None)
        or next((r for r in matrix if r["verdict"] == "TIGHT"), None)
        or next((r for r in matrix if r["verdict"] == "OFFLOAD"), None)
        or matrix[3]
    )

    if args.json:
        print(
            json.dumps(
                {
                    "hardware": asdict(hw),
                    "model": asdict(model),
                    "context_length": args.context,
                    "kv_dtype": args.kv_dtype,
                    "recommended": best,
                    "matrix": matrix,
                },
                indent=2,
            )
        )
        return 0

    use_color = (not args.no_color) and sys.stdout.isatty() and os.environ.get("NO_COLOR") is None

    print()
    print(ansi("  MODELFIT — Will It Run on My PC?", "1;35", use_color))
    print("  " + "-" * 74)
    gpu_str = f"{hw.gpu_count}x {hw.gpu_name}" if hw.gpu_count > 1 else hw.gpu_name
    print(
        f"  Hardware : {ansi(gpu_str, '1;37', use_color)} | "
        f"VRAM: {hw.vram_gb * hw.gpu_count:.1f} GB | RAM: {hw.system_ram_gb:.1f} GB | "
        f"BW: {hw.bandwidth_gb_s:.0f} GB/s"
    )
    moe_info = (
        f" (MoE {model.num_experts_per_tok}/{model.num_local_experts}, {model.active_params_b}B active)"
        if model.num_local_experts
        else ""
    )
    print(
        f"  Model    : {ansi(model.repo_id, '1;36', use_color)} [{model.source}] "
        f"— {model.total_params_b}B{moe_info}"
    )
    print(
        f"  Context  : {args.context:,} tokens | KV Cache: {args.kv_dtype} | "
        f"GQA Heads: {model.num_attention_heads}Q / {model.num_key_value_heads}KV"
    )
    print("  " + "-" * 74)
    print(
        f"  {'QUANT':<8} {'WEIGHTS':>9} {'KV CACHE':>10} {'TOTAL':>9} {'EST. SPEED':>12}   {'VERDICT'}"
    )
    print("  " + "-" * 74)

    color_map = {"green": "1;32", "yellow": "1;33", "red": "1;31"}
    for r in matrix:
        speed = f"{r['est_tok_s']:.1f} tok/s" if r["est_tok_s"] > 0 else "N/A"
        verdict_str = ansi(r["label"], color_map[r["color"]], use_color)
        print(
            f"  {r['quant']:<8} {r['weights_gb']:>6.2f} GB {r['kv_cache_gb']:>7.2f} GB "
            f"{r['total_vram_gb']:>6.2f} GB {speed:>12}   {verdict_str}"
        )

    print("  " + "-" * 74)
    ollama_cmd = (
        f"ollama run {model.ollama_tag}"
        if model.ollama_tag
        else f"ollama run hf.co/{model.repo_id}:{best['quant']}"
    )
    print(f"  Recommended : {ansi(best['quant'], '1;33', use_color)} ({best['label']})")
    print(f"  Quick Run   : {ansi(ollama_cmd, '36', use_color)}")
    print(
        f"  llama.cpp   : llama-server -hf {model.repo_id}:{best['quant']} "
        f"--ctx-size {args.context} --flash-attn"
    )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
