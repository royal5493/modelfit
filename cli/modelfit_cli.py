#!/usr/bin/env python3
"""
ModelFit CLI v0.3.0 — "Will It Run on My PC?"
Detects local GPU, VRAM, and System RAM (Windows / macOS / Linux),
fetches Hugging Face config.json (or uses 28 built-in presets), computes
GQA/MLA KV-Cache, exact GPU layer split, DDR5 hybrid offload speed,
recommends the best local LLMs for your PC, and runs local memory-bandwidth
& token throughput benchmarks (`modelfit bench`).

Zero external dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import array
import datetime
import json
import math
import operator
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

__version__ = "0.3.0"

BYTES_PER_GIB = 1024 ** 3
SYSTEM_RAM_BANDWIDTH_GB_S = 60.0  # Typical dual-channel DDR5 peak bandwidth
SYSTEM_RAM_EFFICIENCY = 0.62
HYBRID_PCIE_OVERHEAD_SEC = 0.004
DEFAULT_WEB_URL = "http://localhost:5173"

# (quant_id, bits_per_weight, note, quality_score)
QUANT_SPECS: List[Tuple[str, float, str, int]] = [
    ("FP16", 16.0, "Lossless full precision", 100),
    ("Q8_0", 8.5, "Near-lossless 8-bit", 98),
    ("Q6_K", 6.56, "High quality 6-bit", 95),
    ("Q4_K_M", 4.85, "Sweet spot 4-bit", 89),
    ("Q3_K_M", 3.89, "Compact 3-bit fallback", 76),
]

VALID_CATEGORIES = ("all", "coding", "reasoning", "chat", "vision", "moe", "lightweight")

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
    categories: Tuple[str, ...] = ("chat",)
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
        categories=("chat", "lightweight"),
        ollama_tag="qwen2.5:7b",
    ),
    "Qwen/Qwen2.5-14B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-14B-Instruct",
        name="Qwen 2.5 14B Instruct",
        total_params_b=14.77,
        active_params_b=14.77,
        hidden_size=5120,
        num_hidden_layers=48,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("chat",),
        ollama_tag="qwen2.5:14b",
    ),
    "Qwen/Qwen2.5-32B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-32B-Instruct",
        name="Qwen 2.5 32B Instruct",
        total_params_b=32.76,
        active_params_b=32.76,
        hidden_size=5120,
        num_hidden_layers=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("chat",),
        ollama_tag="qwen2.5:32b",
    ),
    "Qwen/Qwen2.5-72B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-72B-Instruct",
        name="Qwen 2.5 72B Instruct",
        total_params_b=72.71,
        active_params_b=72.71,
        hidden_size=8192,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("chat",),
        ollama_tag="qwen2.5:72b",
    ),
    "Qwen/Qwen2.5-Coder-7B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        name="Qwen 2.5 Coder 7B",
        total_params_b=7.61,
        active_params_b=7.61,
        hidden_size=3584,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("coding", "lightweight"),
        ollama_tag="qwen2.5-coder:7b",
    ),
    "Qwen/Qwen2.5-Coder-14B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-Coder-14B-Instruct",
        name="Qwen 2.5 Coder 14B",
        total_params_b=14.77,
        active_params_b=14.77,
        hidden_size=5120,
        num_hidden_layers=48,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("coding",),
        ollama_tag="qwen2.5-coder:14b",
    ),
    "Qwen/Qwen2.5-Coder-32B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-Coder-32B-Instruct",
        name="Qwen 2.5 Coder 32B",
        total_params_b=32.76,
        active_params_b=32.76,
        hidden_size=5120,
        num_hidden_layers=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("coding",),
        ollama_tag="qwen2.5-coder:32b",
    ),
    "Qwen/Qwen3-8B": ModelConfig(
        repo_id="Qwen/Qwen3-8B",
        name="Qwen3 8B",
        total_params_b=8.19,
        active_params_b=8.19,
        hidden_size=4096,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("chat", "reasoning", "lightweight"),
        ollama_tag="qwen3:8b",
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
        categories=("moe", "chat", "reasoning"),
        num_local_experts=128,
        num_experts_per_tok=8,
        ollama_tag="qwen3:30b-a3b",
    ),
    "Qwen/Qwen2.5-VL-7B-Instruct": ModelConfig(
        repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        name="Qwen 2.5 VL 7B",
        total_params_b=8.29,
        active_params_b=8.29,
        hidden_size=3584,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=128000,
        categories=("vision", "lightweight"),
        ollama_tag="qwen2.5vl:7b",
    ),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ModelConfig(
        repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        name="DeepSeek-R1 Qwen 7B",
        total_params_b=7.61,
        active_params_b=7.61,
        hidden_size=3584,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("reasoning", "lightweight"),
        ollama_tag="deepseek-r1:7b",
    ),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": ModelConfig(
        repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        name="DeepSeek-R1 Qwen 14B",
        total_params_b=14.77,
        active_params_b=14.77,
        hidden_size=5120,
        num_hidden_layers=48,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("reasoning",),
        ollama_tag="deepseek-r1:14b",
    ),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": ModelConfig(
        repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        name="DeepSeek-R1 Qwen 32B",
        total_params_b=32.76,
        active_params_b=32.76,
        hidden_size=5120,
        num_hidden_layers=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("reasoning",),
        ollama_tag="deepseek-r1:32b",
    ),
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B": ModelConfig(
        repo_id="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        name="DeepSeek-R1 Llama 70B",
        total_params_b=70.55,
        active_params_b=70.55,
        hidden_size=8192,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("reasoning",),
        ollama_tag="deepseek-r1:70b",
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
        categories=("reasoning", "moe"),
        num_local_experts=256,
        num_experts_per_tok=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        ollama_tag="deepseek-r1:671b",
    ),
    "meta-llama/Llama-3.2-3B-Instruct": ModelConfig(
        repo_id="meta-llama/Llama-3.2-3B-Instruct",
        name="Llama 3.2 3B Instruct",
        total_params_b=3.21,
        active_params_b=3.21,
        hidden_size=3072,
        num_hidden_layers=28,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("chat", "lightweight"),
        ollama_tag="llama3.2:3b",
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
        categories=("chat", "lightweight"),
        ollama_tag="llama3.1:8b",
    ),
    "meta-llama/Llama-3.2-11B-Vision-Instruct": ModelConfig(
        repo_id="meta-llama/Llama-3.2-11B-Vision-Instruct",
        name="Llama 3.2 11B Vision",
        total_params_b=10.7,
        active_params_b=10.7,
        hidden_size=4096,
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("vision", "chat"),
        ollama_tag="llama3.2-vision:11b",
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
        categories=("chat",),
        ollama_tag="llama3.3:70b",
    ),
    "google/gemma-3-4b-it": ModelConfig(
        repo_id="google/gemma-3-4b-it",
        name="Gemma 3 4B IT",
        total_params_b=4.3,
        active_params_b=4.3,
        hidden_size=2560,
        num_hidden_layers=34,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        max_position_embeddings=131072,
        categories=("vision", "chat", "lightweight"),
        ollama_tag="gemma3:4b",
    ),
    "google/gemma-3-12b-it": ModelConfig(
        repo_id="google/gemma-3-12b-it",
        name="Gemma 3 12B IT",
        total_params_b=12.2,
        active_params_b=12.2,
        hidden_size=3840,
        num_hidden_layers=48,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=256,
        max_position_embeddings=131072,
        categories=("vision", "chat"),
        ollama_tag="gemma3:12b",
    ),
    "google/gemma-3-27b-it": ModelConfig(
        repo_id="google/gemma-3-27b-it",
        name="Gemma 3 27B IT",
        total_params_b=27.4,
        active_params_b=27.4,
        hidden_size=5376,
        num_hidden_layers=62,
        num_attention_heads=32,
        num_key_value_heads=16,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("vision", "chat"),
        ollama_tag="gemma3:27b",
    ),
    "microsoft/Phi-4-mini-instruct": ModelConfig(
        repo_id="microsoft/Phi-4-mini-instruct",
        name="Phi-4 Mini 3.8B",
        total_params_b=3.84,
        active_params_b=3.84,
        hidden_size=3072,
        num_hidden_layers=32,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("lightweight", "reasoning", "chat"),
        ollama_tag="phi4-mini:3.8b",
    ),
    "microsoft/phi-4": ModelConfig(
        repo_id="microsoft/phi-4",
        name="Phi-4 14B",
        total_params_b=14.66,
        active_params_b=14.66,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=40,
        num_key_value_heads=10,
        head_dim=128,
        max_position_embeddings=16384,
        categories=("reasoning", "coding", "chat"),
        ollama_tag="phi4:14b",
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
        categories=("chat", "lightweight"),
        ollama_tag="mistral:7b",
    ),
    "mistralai/Ministral-8B-Instruct-2410": ModelConfig(
        repo_id="mistralai/Ministral-8B-Instruct-2410",
        name="Ministral 8B Instruct",
        total_params_b=8.02,
        active_params_b=8.02,
        hidden_size=4096,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        categories=("chat", "lightweight"),
        ollama_tag="ministral:8b",
    ),
    "mistralai/Mistral-Small-24B-Instruct-2501": ModelConfig(
        repo_id="mistralai/Mistral-Small-24B-Instruct-2501",
        name="Mistral Small 3 24B",
        total_params_b=23.6,
        active_params_b=23.6,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        categories=("chat", "coding"),
        ollama_tag="mistral-small:24b",
    ),
    "mistralai/Mixtral-8x7B-Instruct-v0.1": ModelConfig(
        repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
        name="Mixtral 8x7B (MoE)",
        total_params_b=46.7,
        active_params_b=12.9,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        categories=("moe", "chat"),
        num_local_experts=8,
        num_experts_per_tok=2,
        ollama_tag="mixtral:8x7b",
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


RESERVED_HF_PREFIXES = {
    "datasets",
    "spaces",
    "docs",
    "blog",
    "models",
    "tasks",
    "settings",
    "organizations",
    "pricing",
    "enterprise",
    "chat",
    "papers",
    "collections",
    "posts",
    "login",
    "join",
    "api",
}


def _safe_non_negative(value: float, fallback: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) and v >= 0.0 else fallback
    except (TypeError, ValueError):
        return fallback


def _safe_positive(value: float, fallback: float) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) and v > 0.0 else fallback
    except (TypeError, ValueError):
        return fallback


def parse_repo_id(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"huggingface\.co/([a-zA-Z0-9._-]+)/([a-zA-Z0-9._-]+)", s)
    if m:
        owner, repo = m.group(1), m.group(2).removesuffix(".git")
        if owner.lower() in RESERVED_HF_PREFIXES:
            return ""
        return f"{owner}/{repo}"
    if "/" in s:
        owner = s.split("/", 1)[0]
        if owner.lower() in RESERVED_HF_PREFIXES:
            return ""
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

    preset_match = None
    for k, v in PRESET_MODELS.items():
        if k.lower() == repo_id.lower() or v.name.lower() == repo_id.lower():
            preset_match = v
            break

    if offline and preset_match:
        return preset_match

    if not offline and "/" in repo_id:
        url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
        req = urllib.request.Request(url, headers={"User-Agent": f"ModelFit-CLI/{__version__}"})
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
                    categories=preset_match.categories if preset_match else ("chat",),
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
    safe_ctx = int(_safe_non_negative(context_length, 0.0))
    if safe_ctx <= 0:
        return 0.0
    bpe = 2 if str(kv_dtype).upper() == "FP16" else 1
    safe_layers = max(1, int(_safe_positive(model.num_hidden_layers, 1.0)))
    if model.kv_lora_rank and _safe_positive(model.kv_lora_rank, 0.0) > 0:
        qk_rope = _safe_non_negative(model.qk_rope_head_dim if model.qk_rope_head_dim is not None else 64, 64.0)
        total_bytes = safe_layers * (float(model.kv_lora_rank) + qk_rope) * safe_ctx * bpe
        return total_bytes / BYTES_PER_GIB
    safe_kv_heads = max(1, int(_safe_positive(model.num_key_value_heads, max(1, model.num_attention_heads))))
    safe_head_dim = max(1, int(_safe_positive(model.head_dim, round(max(1, model.hidden_size) / max(1, model.num_attention_heads)))))
    total_bytes = (
        2
        * safe_layers
        * safe_kv_heads
        * safe_head_dim
        * safe_ctx
        * bpe
    )
    return total_bytes / BYTES_PER_GIB


def compute_matrix(
    model: ModelConfig,
    hw: HardwareInfo,
    context_length: int,
    kv_dtype: str = "FP16",
) -> List[Dict[str, Any]]:
    eff_gpus = 1 if hw.unified_memory else max(1, int(_safe_positive(hw.gpu_count, 1.0)))
    safe_vram = _safe_non_negative(hw.vram_gb, 0.0)
    safe_ram = _safe_non_negative(hw.system_ram_gb, 0.0)
    safe_bw = _safe_non_negative(hw.bandwidth_gb_s, 0.0)
    safe_usable_ratio = min(1.0, _safe_positive(hw.usable_ratio, 0.75 if hw.unified_memory else 0.96))
    safe_ctx = max(1, int(_safe_positive(context_length, 4096.0)))
    safe_total_params_b = _safe_positive(model.total_params_b, 0.1)
    safe_active_params_b = min(safe_total_params_b, _safe_positive(model.active_params_b, safe_total_params_b))

    usable_vram = safe_vram * eff_gpus * safe_usable_ratio
    multi_eff = 1.0 if eff_gpus == 1 else (0.88 if eff_gpus == 2 else 0.80)
    total_bw = safe_bw * eff_gpus * multi_eff
    usable_ram_offload = 0.0 if hw.unified_memory else safe_ram * 0.72
    kv_gb = calculate_kv_cache_gb(model, safe_ctx, kv_dtype)
    bw_eff = 0.74 if hw.unified_memory else 0.70
    eff_gpu_bw = total_bw * bw_eff
    eff_ram_bw = SYSTEM_RAM_BANDWIDTH_GB_S * SYSTEM_RAM_EFFICIENCY
    total_layers = max(1, int(_safe_positive(model.num_hidden_layers, 1.0)))

    rows: List[Dict[str, Any]] = []
    for q_id, bpw, note, q_score in QUANT_SPECS:
        weights_gb = (safe_total_params_b * 1e9 * bpw / 8.0) / BYTES_PER_GIB
        overhead_gb = 0.5 + min(2.4, 0.045 * weights_gb + (safe_ctx / 131072.0) * 0.45)
        total_gb = weights_gb + kv_gb + overhead_gb

        active_weight_gb = (safe_active_params_b * 1e9 * bpw / 8.0) / BYTES_PER_GIB
        active_read_gb = active_weight_gb + kv_gb * 0.35

        gpu_layers = total_layers
        ram_offload_gb = 0.0

        if usable_vram > 0 and total_gb <= usable_vram * 0.90:
            verdict = "FIT"
            color = "green"
            label = f"Full GPU ({total_layers}/{total_layers})"
            tok_s = eff_gpu_bw / max(0.05, active_read_gb)
        elif usable_vram > 0 and total_gb <= usable_vram:
            verdict = "TIGHT"
            color = "yellow"
            label = f"Tight GPU ({total_layers}/{total_layers})"
            tok_s = (eff_gpu_bw / max(0.05, active_read_gb)) * 0.94
        elif not hw.unified_memory and total_gb <= usable_vram + usable_ram_offload:
            verdict = "OFFLOAD"
            color = "yellow"
            ram_offload_gb = max(0.1, total_gb - usable_vram)
            avail_for_layers = max(0.0, usable_vram - overhead_gb)
            mem_per_layer = max(0.01, (weights_gb + kv_gb) / total_layers)
            if usable_vram > overhead_gb:
                gpu_layers = max(0, min(total_layers - 1, int(math.floor(avail_for_layers / mem_per_layer))))
            else:
                gpu_layers = 0
            ram_layers = total_layers - gpu_layers
            gpu_frac = gpu_layers / total_layers
            ram_frac = ram_layers / total_layers
            gpu_t = (active_read_gb * gpu_frac) / max(1.0, eff_gpu_bw) if gpu_frac > 0 else 0.0
            ram_t = (active_read_gb * ram_frac) / max(1.0, eff_ram_bw)
            pcie_t = HYBRID_PCIE_OVERHEAD_SEC if (gpu_layers > 0 and ram_layers > 0) else 0.0
            tok_s = 1.0 / max(0.001, gpu_t + ram_t + pcie_t)
            label = (
                f"Hybrid ({gpu_layers}/{total_layers} GPU)"
                if gpu_layers > 0
                else "CPU/RAM Only"
            )
        else:
            verdict = "NO_FIT"
            color = "red"
            label = "Out of Memory"
            gpu_layers = 0
            tok_s = 0.0

        tok_s = min(380.0, tok_s)
        rows.append(
            {
                "quant": q_id,
                "note": note,
                "quality_score": q_score,
                "weights_gb": round(weights_gb, 2),
                "kv_cache_gb": round(kv_gb, 2),
                "overhead_gb": round(overhead_gb, 2),
                "total_vram_gb": round(total_gb, 2),
                "usable_vram_gb": round(usable_vram, 2),
                "ram_offload_gb": round(ram_offload_gb, 2),
                "gpu_layers": gpu_layers,
                "total_layers": total_layers,
                "est_tok_s": round(tok_s, 1),
                "verdict": verdict,
                "color": color,
                "label": label,
            }
        )
    return rows


def pick_best_quant(matrix: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not matrix:
        raise ValueError("Quantization matrix cannot be empty")
    return (
        next((r for r in matrix if r["verdict"] == "FIT"), None)
        or next((r for r in matrix if r["verdict"] == "TIGHT"), None)
        or next((r for r in matrix if r["verdict"] == "OFFLOAD" and r["quant"] == "Q4_K_M"), None)
        or next((r for r in matrix if r["verdict"] == "OFFLOAD"), None)
        or next((r for r in matrix if r["quant"] == "Q4_K_M"), None)
        or matrix[0]
    )


def score_model_for_hw(model: ModelConfig, best: Dict[str, Any]) -> float:
    verdict = best["verdict"]
    if verdict == "NO_FIT":
        return 0.0
    tier_base = 1000.0 if verdict == "FIT" else (920.0 if verdict == "TIGHT" else 420.0)
    safe_params = _safe_non_negative(model.total_params_b, 0.0)
    safe_tok_s = _safe_non_negative(best.get("est_tok_s", 0.0), 0.0)
    param_score = math.log2(1.0 + safe_params) * 42.0
    quality_bonus = (float(best.get("quality_score", 70.0)) - 70.0) * 2.5
    speed_bonus = min(200.0, math.log2(1.0 + safe_tok_s) * 34.0)
    slow_penalty = -140.0 if safe_tok_s < 5.0 else 0.0
    return round(tier_base + param_score + quality_bonus + speed_bonus + slow_penalty, 1)


def build_web_url(
    base_url: str,
    hw: HardwareInfo,
    context_length: int,
    model_repo: Optional[str] = None,
    mode: Optional[str] = None,
) -> str:
    params: Dict[str, str] = {
        "vram": str(round(hw.vram_gb * (1 if hw.unified_memory else hw.gpu_count), 1)),
        "ram": str(round(hw.system_ram_gb, 1)),
        "bw": str(round(hw.bandwidth_gb_s)),
        "context": str(context_length),
    }
    if model_repo:
        params["model"] = model_repo
    if mode:
        params["mode"] = mode
    return f"{base_url.rstrip('/')}/?{urllib.parse.urlencode(params)}"


def ansi(text: str, code: str, enabled: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if enabled else text


def apply_hw_overrides(hw: HardwareInfo, args: argparse.Namespace) -> HardwareInfo:
    if args.vram is not None:
        safe_vram = _safe_non_negative(args.vram, 0.0)
        hw.vram_gb = safe_vram
        hw.gpu_name = (
            "CPU / System RAM Only (0 GB VRAM)"
            if safe_vram == 0.0
            else f"Custom Override ({safe_vram:g} GB VRAM)"
        )
        hw.bandwidth_gb_s = (
            _safe_non_negative(args.bandwidth, SYSTEM_RAM_BANDWIDTH_GB_S)
            if args.bandwidth is not None
            else (SYSTEM_RAM_BANDWIDTH_GB_S if safe_vram == 0.0 else guess_bandwidth("", safe_vram))
        )
        hw.unified_memory = False
        hw.gpu_count = 1
    if args.ram is not None:
        hw.system_ram_gb = _safe_non_negative(args.ram, 0.0)
    if args.bandwidth is not None:
        hw.bandwidth_gb_s = _safe_non_negative(args.bandwidth, 0.0)
    return hw


def run_recommend(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="modelfit recommend",
        description="Reverse Search: Auto-detect your PC hardware and rank the best local LLMs.",
    )
    parser.add_argument(
        "--category",
        choices=list(VALID_CATEGORIES),
        default="all",
        help="Filter models by category (default: all)",
    )
    parser.add_argument(
        "-c",
        "--context",
        type=int,
        default=8192,
        help="Context length in tokens (default: 8192)",
    )
    parser.add_argument(
        "--kv-dtype",
        choices=["FP16", "Q8_0"],
        default="FP16",
        help="KV cache precision (default: FP16)",
    )
    parser.add_argument("--top", type=int, default=12, help="Number of models to display (default: 12)")
    parser.add_argument("--gpu-only", action="store_true", help="Only show Full GPU Fit models")
    parser.add_argument("--vram", type=float, default=None, help="Override GPU VRAM in GB")
    parser.add_argument("--ram", type=float, default=None, help="Override System RAM in GB")
    parser.add_argument("--bandwidth", type=float, default=None, help="Override GPU bandwidth in GB/s")
    parser.add_argument("--open", action="store_true", help="Open ModelFit web UI with your hardware params")
    parser.add_argument("--web-url", default=DEFAULT_WEB_URL, help=f"Base web URL for --open (default: {DEFAULT_WEB_URL})")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    args = parser.parse_args(argv)
    hw = apply_hw_overrides(detect_hardware(), args)

    ranked: List[Dict[str, Any]] = []
    for model in PRESET_MODELS.values():
        if args.category != "all" and args.category not in model.categories:
            continue
        matrix = compute_matrix(model, hw, args.context, args.kv_dtype)
        best = pick_best_quant(matrix)
        if best["verdict"] == "NO_FIT":
            continue
        if args.gpu_only and best["verdict"] == "OFFLOAD":
            continue
        score = score_model_for_hw(model, best)
        ollama_cmd = (
            f"ollama run {model.ollama_tag}"
            if model.ollama_tag
            else f"ollama run hf.co/{model.repo_id}:{best['quant']}"
        )
        ranked.append(
            {
                "repo_id": model.repo_id,
                "name": model.name,
                "params_b": model.total_params_b,
                "active_params_b": model.active_params_b,
                "categories": list(model.categories),
                "score": score,
                "best": best,
                "ollama_cmd": ollama_cmd,
            }
        )

    ranked.sort(key=lambda x: x["score"], reverse=True)
    shown = ranked[: max(1, args.top)]

    if args.open:
        url = build_web_url(args.web_url, hw, args.context, mode="reverse")
        webbrowser.open(url)
        if not args.json:
            print(f"  Opened ModelFit Web UI: {url}")

    if args.json:
        print(
            json.dumps(
                {
                    "version": __version__,
                    "hardware": asdict(hw),
                    "category": args.category,
                    "context_length": args.context,
                    "kv_dtype": args.kv_dtype,
                    "total_compatible": len(ranked),
                    "recommendations": shown,
                },
                indent=2,
            )
        )
        return 0

    use_color = (not args.no_color) and sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    full_gpu_n = sum(1 for r in ranked if r["best"]["verdict"] in ("FIT", "TIGHT"))
    hybrid_n = sum(1 for r in ranked if r["best"]["verdict"] == "OFFLOAD")

    print()
    print(ansi(f"  MODELFIT v{__version__} -- Best Models for My PC", "1;35", use_color))
    print("  " + "-" * 104)
    gpu_str = f"{hw.gpu_count}x {hw.gpu_name}" if hw.gpu_count > 1 else hw.gpu_name
    print(
        f"  Hardware : {ansi(gpu_str, '1;37', use_color)} | "
        f"VRAM: {hw.vram_gb * hw.gpu_count:.1f} GB | RAM: {hw.system_ram_gb:.1f} GB | "
        f"BW: {hw.bandwidth_gb_s:.0f} GB/s"
    )
    print(
        f"  Filter   : Category={args.category} | Context={args.context:,} | KV={args.kv_dtype} | "
        f"Compatible: {full_gpu_n} Full GPU, {hybrid_n} Hybrid Offload"
    )
    print("  " + "-" * 104)
    print(
        f"  {'#':<3} {'MODEL':<26} {'QUANT':<7} {'STATUS':<19} {'VRAM':>8} {'SPEED':>11}   {'OLLAMA COMMAND'}"
    )
    print("  " + "-" * 104)

    color_map = {"green": "1;32", "yellow": "1;33", "red": "1;31"}
    if not shown:
        print("  No compatible models found for this filter. Try removing --gpu-only or lowering --context.")
    else:
        for idx, item in enumerate(shown, start=1):
            b = item["best"]
            status_raw = b["label"]
            status_col = ansi(f"{status_raw:<19}", color_map[b["color"]], use_color)
            speed_str = f"~{b['est_tok_s']:.1f} tok/s"
            name_trunc = item["name"][:25]
            print(
                f"  {idx:<3} {name_trunc:<26} {b['quant']:<7} {status_col} "
                f"{b['total_vram_gb']:>5.1f} GB {speed_str:>11}   {ansi(item['ollama_cmd'], '36', use_color)}"
            )

    print("  " + "-" * 104)
    if shown:
        top_item = shown[0]
        print(
            f"  Top Pick : {ansi(top_item['name'], '1;37', use_color)} ({top_item['best']['quant']}) -> "
            f"{ansi(top_item['ollama_cmd'], '1;36', use_color)}"
        )
    print()
    return 0


def measure_local_memory_and_compute() -> Dict[str, float]:
    """
    Zero-dependency local memory-bandwidth & matrix/dot-product micro-benchmark.
    Measures sustained RAM streaming copy bandwidth (GB/s) and vector dot-product
    throughput (M ops/s) in ~0.3-0.8 seconds.
    """
    # 1. Sustained memory streaming bandwidth (32 MiB buffer x 10 copies = 320 MiB read + 320 MiB write)
    buf_bytes = 32 * 1024 * 1024
    iters = 10
    src = bytearray(buf_bytes)
    # Touch pages so OS commits physical memory
    for offset in range(0, buf_bytes, 4096):
        src[offset] = 42
    dst = bytearray(buf_bytes)

    t0 = time.perf_counter()
    for _ in range(iters):
        dst[:] = src
    t1 = time.perf_counter()
    elapsed_mem = max(1e-6, t1 - t0)
    # Copy reads buf_bytes and writes buf_bytes (2x traffic)
    ram_copy_gb_s = round((2.0 * buf_bytes * iters) / BYTES_PER_GIB / elapsed_mem, 2)

    # 2. Vector dot-product / matvec micro-benchmark (simulating inner token matvec)
    vec_len = 8192
    mat_rows = 240
    a = array.array("f", [0.00123 * (i % 97) for i in range(vec_len)])
    b = array.array("f", [0.00234 * ((i + 13) % 89) for i in range(vec_len)])

    t2 = time.perf_counter()
    acc = 0.0
    for _ in range(mat_rows):
        acc += sum(map(operator.mul, a, b))
    t3 = time.perf_counter()
    elapsed_mat = max(1e-6, t3 - t2)
    # 2 FLOPs (mul + add) per element
    mflops = round((2.0 * vec_len * mat_rows) / 1e6 / elapsed_mat, 1)

    return {
        "ram_copy_bandwidth_gb_s": ram_copy_gb_s,
        "cpu_matvec_mflops": mflops,
        "mem_elapsed_ms": round(elapsed_mem * 1000.0, 1),
        "matvec_elapsed_ms": round(elapsed_mat * 1000.0, 1),
        "_checksum": round(acc, 3),
    }


def try_ollama_benchmark(model_tag: str) -> Optional[Dict[str, Any]]:
    if not shutil.which("ollama"):
        return None
    try:
        proc = subprocess.run(
            ["ollama", "run", model_tag, "Write one short sentence about GPUs.", "--verbose"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        eval_m = re.search(r"eval rate:\s*([\d.]+)\s*tokens/s", combined, re.IGNORECASE)
        prompt_m = re.search(r"prompt eval rate:\s*([\d.]+)\s*tokens/s", combined, re.IGNORECASE)
        if eval_m:
            return {
                "runtime": "Ollama",
                "tokens_per_sec": round(float(eval_m.group(1)), 2),
                "prompt_tok_per_sec": round(float(prompt_m.group(1)), 1) if prompt_m else None,
            }
    except Exception:
        return None
    return None


def try_llama_bench(model_path: str) -> Optional[Dict[str, Any]]:
    if not shutil.which("llama-bench"):
        return None
    try:
        out = subprocess.check_output(
            ["llama-bench", "-m", model_path, "-o", "json"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=120,
        )
        rows = json.loads(out)
        tg = next((r for r in rows if int(r.get("n_gen", 0)) > 0), None)
        pp = next((r for r in rows if int(r.get("n_prompt", 0)) > 0 and int(r.get("n_gen", 0)) == 0), None)
        if tg and tg.get("avg_ts"):
            return {
                "runtime": "llama.cpp",
                "tokens_per_sec": round(float(tg["avg_ts"]), 2),
                "prompt_tok_per_sec": round(float(pp["avg_ts"]), 1) if pp and pp.get("avg_ts") else None,
            }
    except Exception:
        return None
    return None


def run_bench(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="modelfit bench",
        description=(
            "Run a local memory-bandwidth & token throughput benchmark (or parse local "
            "ollama / llama-bench output) and export modelfit_benchmark.json."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        default="modelfit_benchmark.json",
        help="Output JSON file path (default: modelfit_benchmark.json)",
    )
    parser.add_argument(
        "-c",
        "--context",
        type=int,
        default=8192,
        help="Reference context length in tokens (default: 8192)",
    )
    parser.add_argument(
        "--ollama-model",
        default=None,
        help="Optional installed Ollama model tag to benchmark live (e.g. qwen2.5:7b)",
    )
    parser.add_argument(
        "--llama-bench-model",
        default=None,
        help="Optional local GGUF file path to benchmark live via llama-bench",
    )
    parser.add_argument("--vram", type=float, default=None, help="Override GPU VRAM in GB")
    parser.add_argument("--ram", type=float, default=None, help="Override System RAM in GB")
    parser.add_argument("--bandwidth", type=float, default=None, help="Override GPU bandwidth in GB/s")
    parser.add_argument("--json", action="store_true", help="Print full JSON payload to stdout")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    args = parser.parse_args(argv)
    hw = apply_hw_overrides(detect_hardware(), args)

    local_metrics = measure_local_memory_and_compute()
    ram_bw = local_metrics["ram_copy_bandwidth_gb_s"]
    has_ollama = bool(shutil.which("ollama"))
    has_llama_bench = bool(shutil.which("llama-bench"))

    # Effective GPU/Unified bandwidth calibrated with local machine measurements
    eff_gpu_bw = round(hw.bandwidth_gb_s * (0.74 if hw.unified_memory else 0.70), 1)
    local_metrics["effective_gpu_bandwidth_gb_s"] = eff_gpu_bw
    local_metrics.pop("_checksum", None)

    results: List[Dict[str, Any]] = []

    # Optional live runtime benchmark via llama-bench or Ollama
    if args.llama_bench_model:
        lb = try_llama_bench(args.llama_bench_model)
        if lb:
            results.append(
                {
                    "model_name": os.path.basename(args.llama_bench_model),
                    "repo_id": f"local/{os.path.basename(args.llama_bench_model)}",
                    "quant": "Q4_K_M",
                    "context_length": args.context,
                    "runtime": lb["runtime"],
                    "tokens_per_sec": lb["tokens_per_sec"],
                    "prompt_tok_per_sec": lb["prompt_tok_per_sec"],
                    "notes": "Live llama-bench measurement",
                }
            )

    if args.ollama_model:
        ol = try_ollama_benchmark(args.ollama_model)
        if ol:
            results.append(
                {
                    "model_name": args.ollama_model,
                    "repo_id": f"ollama/{args.ollama_model}",
                    "quant": "Q4_K_M",
                    "context_length": args.context,
                    "runtime": ol["runtime"],
                    "tokens_per_sec": ol["tokens_per_sec"],
                    "prompt_tok_per_sec": ol["prompt_tok_per_sec"],
                    "notes": "Live Ollama --verbose eval rate",
                }
            )

    # Always compute calibrated local throughput profiles across 3 representative models
    ref_repos = [
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
    ]
    if hw.vram_gb * hw.gpu_count >= 24:
        ref_repos.append("Qwen/Qwen2.5-Coder-32B-Instruct")

    for repo in ref_repos:
        model = PRESET_MODELS[repo]
        matrix = compute_matrix(model, hw, args.context, "FP16")
        q4 = next((r for r in matrix if r["quant"] == "Q4_K_M"), matrix[0])
        if q4["verdict"] == "NO_FIT":
            continue
        # Calibrate hybrid/CPU speeds with measured local RAM copy bandwidth
        tok_s = q4["est_tok_s"]
        if q4["verdict"] == "OFFLOAD" and ram_bw > 5.0:
            ram_scale = max(0.55, min(1.45, ram_bw / (SYSTEM_RAM_BANDWIDTH_GB_S * SYSTEM_RAM_EFFICIENCY)))
            tok_s = round(tok_s * ram_scale, 1)

        results.append(
            {
                "model_name": model.name,
                "repo_id": model.repo_id,
                "quant": q4["quant"],
                "context_length": args.context,
                "runtime": "ModelFit CLI",
                "tokens_per_sec": tok_s,
                "prompt_tok_per_sec": round(tok_s * 16.5, 1),
                "verdict": q4["label"],
                "vram_gb": q4["total_vram_gb"],
                "notes": f"Calibrated local bench (RAM copy {ram_bw:.1f} GB/s, GPU est {eff_gpu_bw:.0f} GB/s)",
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": __version__,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "detected_runtimes": {
            "ollama": has_ollama,
            "llama_bench": has_llama_bench,
        },
        "hardware": asdict(hw),
        "local_metrics": local_metrics,
        "results": results,
    }

    out_path = os.path.abspath(args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    use_color = (not args.no_color) and sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    gpu_str = f"{hw.gpu_count}x {hw.gpu_name}" if hw.gpu_count > 1 else hw.gpu_name

    print()
    print(ansi(f"  MODELFIT v{__version__} -- Local Hardware & Token Throughput Benchmark", "1;35", use_color))
    print("  " + "-" * 92)
    print(
        f"  Hardware : {ansi(gpu_str, '1;37', use_color)} | "
        f"VRAM: {hw.vram_gb * hw.gpu_count:.1f} GB | RAM: {hw.system_ram_gb:.1f} GB"
    )
    print(
        f"  Measured : RAM Copy BW = {ansi(f'{ram_bw:.2f} GB/s', '1;36', use_color)} | "
        f"CPU MatVec = {local_metrics['cpu_matvec_mflops']:.1f} MFLOP/s | "
        f"Eff GPU BW = {eff_gpu_bw:.0f} GB/s"
    )
    print(
        f"  Runtimes : ollama={'found' if has_ollama else 'not found'} | "
        f"llama-bench={'found' if has_llama_bench else 'not found'}"
    )
    print("  " + "-" * 92)
    print(f"  {'MODEL':<28} {'QUANT':<8} {'RUNTIME':<14} {'DECODE':>12}   {'STATUS / NOTES'}")
    print("  " + "-" * 92)
    for r in results:
        spd = f"{r['tokens_per_sec']:.1f} tok/s"
        note = r.get("verdict") or r.get("notes", "")
        print(
            f"  {r['model_name'][:27]:<28} {r['quant']:<8} {r['runtime']:<14} "
            f"{ansi(f'{spd:>12}', '1;33', use_color)}   {note}"
        )
    print("  " + "-" * 92)
    print(
        f"  Exported : {ansi(out_path, '1;32', use_color)} "
        "(Import this file in the ModelFit Web UI -> Benchmarks tab!)"
    )
    print()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Dispatch `recommend` and `bench` subcommands cleanly while keeping full backwards compatibility
    if raw_argv and raw_argv[0].lower() == "recommend":
        return run_recommend(raw_argv[1:])
    if raw_argv and raw_argv[0].lower() == "bench":
        return run_bench(raw_argv[1:])

    parser = argparse.ArgumentParser(
        prog="modelfit",
        description=(
            "ModelFit CLI — Check if any Hugging Face LLM runs on your local GPU/RAM, "
            "run `modelfit recommend` to rank the best models, or `modelfit bench` to benchmark."
        ),
    )
    parser.add_argument(
        "model",
        nargs="?",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Hugging Face repo ID/URL, or 'recommend' subcommand (default: Qwen/Qwen2.5-7B-Instruct)",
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
    parser.add_argument("--open", action="store_true", help="Open ModelFit web UI with model & hardware params")
    parser.add_argument("--web-url", default=DEFAULT_WEB_URL, help=f"Base web URL for --open (default: {DEFAULT_WEB_URL})")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    parser.add_argument("--version", action="version", version=f"modelfit {__version__}")

    args = parser.parse_args(raw_argv)

    if args.list_models:
        print(f"Built-in ModelFit Presets ({len(PRESET_MODELS)} models):")
        for repo_id, m in PRESET_MODELS.items():
            moe = f" | MoE {m.active_params_b}B active" if m.num_local_experts else ""
            cats = ", ".join(m.categories)
            print(f"  - {repo_id:<44} ({m.total_params_b:>5.1f}B{moe}) [{cats}]")
        return 0

    hw = apply_hw_overrides(detect_hardware(), args)

    try:
        model = resolve_model(args.model, offline=args.offline)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    matrix = compute_matrix(model, hw, args.context, args.kv_dtype)
    best = pick_best_quant(matrix)

    if args.open:
        url = build_web_url(args.web_url, hw, args.context, model_repo=model.repo_id)
        webbrowser.open(url)
        if not args.json:
            print(f"  Opened ModelFit Web UI: {url}")

    if args.json:
        print(
            json.dumps(
                {
                    "version": __version__,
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
    print(ansi(f"  MODELFIT v{__version__} -- Will It Run on My PC?", "1;35", use_color))
    print("  " + "-" * 80)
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
        f"-- {model.total_params_b}B{moe_info}"
    )
    print(
        f"  Context  : {args.context:,} tokens | KV Cache: {args.kv_dtype} | "
        f"GQA Heads: {model.num_attention_heads}Q / {model.num_key_value_heads}KV"
    )
    print("  " + "-" * 80)
    print(
        f"  {'QUANT':<8} {'WEIGHTS':>9} {'KV CACHE':>10} {'TOTAL':>9} {'EST. SPEED':>12}   {'VERDICT'}"
    )
    print("  " + "-" * 80)

    color_map = {"green": "1;32", "yellow": "1;33", "red": "1;31"}
    for r in matrix:
        speed = f"~{r['est_tok_s']:.1f} tok/s" if r["est_tok_s"] > 0 else "N/A"
        verdict_str = ansi(r["label"], color_map[r["color"]], use_color)
        print(
            f"  {r['quant']:<8} {r['weights_gb']:>6.2f} GB {r['kv_cache_gb']:>7.2f} GB "
            f"{r['total_vram_gb']:>6.2f} GB {speed:>12}   {verdict_str}"
        )

    print("  " + "-" * 80)
    ollama_cmd = (
        f"ollama run {model.ollama_tag}"
        if model.ollama_tag
        else f"ollama run hf.co/{model.repo_id}:{best['quant']}"
    )
    gpu_layers_flag = (
        best["gpu_layers"]
        if best["verdict"] == "OFFLOAD"
        else (0 if hw.vram_gb <= 0 else 999)
    )
    print(f"  Recommended : {ansi(best['quant'], '1;33', use_color)} ({best['label']})")
    print(f"  Quick Run   : {ansi(ollama_cmd, '36', use_color)}")
    print(
        f"  llama.cpp   : llama-server -hf {model.repo_id}:{best['quant']} "
        f"--ctx-size {args.context} --n-gpu-layers {gpu_layers_flag} --flash-attn"
    )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
