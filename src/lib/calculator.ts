import {
  ContextLength,
  FitVerdict,
  HardwareProfile,
  KvCacheDtype,
  ModelSpec,
  QuantCalculation,
  QuantId,
  QuantSpec,
  RunCommandSet,
} from '../types';

export const QUANT_SPECS: QuantSpec[] = [
  {
    id: 'FP16',
    label: 'FP16 / BF16',
    bitsPerWeight: 16.0,
    qualityNote: 'Lossless full precision',
    qualityScore: 100,
  },
  {
    id: 'Q8_0',
    label: 'Q8_0 (8-bit)',
    bitsPerWeight: 8.5,
    qualityNote: 'Virtually indistinguishable from FP16',
    qualityScore: 98,
  },
  {
    id: 'Q6_K',
    label: 'Q6_K (6-bit)',
    bitsPerWeight: 6.56,
    qualityNote: 'Near-lossless, great quality/size balance',
    qualityScore: 95,
  },
  {
    id: 'Q4_K_M',
    label: 'Q4_K_M (4-bit)',
    bitsPerWeight: 4.85,
    qualityNote: 'Sweet spot for local inference',
    qualityScore: 89,
  },
  {
    id: 'Q3_K_M',
    label: 'Q3_K_M (3-bit)',
    bitsPerWeight: 3.89,
    qualityNote: 'Compact fallback, noticeable degradation',
    qualityScore: 76,
  },
];

export const CONTEXT_OPTIONS: { value: ContextLength; label: string }[] = [
  { value: 4096, label: '4K' },
  { value: 16384, label: '16K' },
  { value: 32768, label: '32K' },
  { value: 131072, label: '128K' },
];

const BYTES_PER_GIB = 1024 ** 3;
const SYSTEM_RAM_BANDWIDTH_GB_S = 52; // Typical dual-channel DDR5 effective bandwidth

/**
 * Computes KV Cache memory in GB (GiB), respecting GQA (num_key_value_heads)
 * and DeepSeek Multi-Head Latent Attention (MLA) when kvLoraRank is present.
 */
export function calculateKvCacheGb(
  model: ModelSpec,
  contextLength: number,
  kvDtype: KvCacheDtype = 'FP16'
): number {
  const bytesPerElem = kvDtype === 'FP16' ? 2 : 1;

  // DeepSeek V3 / R1 Multi-Head Latent Attention (MLA) compressed KV cache
  if (model.kvLoraRank && model.kvLoraRank > 0) {
    const qkRope = model.qkRopeHeadDim ?? 64;
    const totalBytes =
      model.numHiddenLayers *
      (model.kvLoraRank + qkRope) *
      contextLength *
      bytesPerElem;
    return totalBytes / BYTES_PER_GIB;
  }

  // Standard MHA / GQA / MQA formula:
  // 2 (K and V) * L * n_kv_heads * head_dim * ctx * bytes_per_elem
  const headDim =
    model.headDim || Math.round(model.hiddenSize / Math.max(1, model.numAttentionHeads));
  const totalBytes =
    2 *
    model.numHiddenLayers *
    model.numKeyValueHeads *
    headDim *
    contextLength *
    bytesPerElem;

  return totalBytes / BYTES_PER_GIB;
}

/**
 * Computes runtime CUDA/Metal context, compute graph buffers, and activation overhead in GB.
 */
export function calculateOverheadGb(weightsGb: number, contextLength: number): number {
  const baseRuntime = 0.5;
  const activationScale = Math.min(2.4, 0.045 * weightsGb + (contextLength / 131072) * 0.45);
  return baseRuntime + activationScale;
}

export interface ComputeOptions {
  model: ModelSpec;
  hardware: HardwareProfile;
  gpuCount: number;
  systemRamGb: number;
  contextLength: ContextLength;
  kvDtype: KvCacheDtype;
}

/**
 * Calculates fit matrix for all 5 quantization tiers.
 */
export function calculateFitMatrix(opts: ComputeOptions): QuantCalculation[] {
  const { model, hardware, gpuCount, systemRamGb, contextLength, kvDtype } = opts;

  const effectiveGpuCount = hardware.unifiedMemory ? 1 : Math.max(1, gpuCount);
  const totalRawVramGb = hardware.vramGb * effectiveGpuCount;
  const usableRatio = hardware.unifiedMemory ? (hardware.usableRatio ?? 0.75) : 0.96;
  const usableVramGb = totalRawVramGb * usableRatio;

  // Multi-GPU scaling has slight tensor-parallel communication overhead
  const multiGpuEfficiency =
    effectiveGpuCount === 1 ? 1.0 : effectiveGpuCount === 2 ? 0.88 : 0.8;
  const totalBandwidthGbS = hardware.bandwidthGbS * effectiveGpuCount * multiGpuEfficiency;

  // Usable system RAM for CPU/RAM layer offloading (discrete GPUs only)
  const usableOffloadRamGb = hardware.unifiedMemory ? 0 : systemRamGb * 0.72;

  const kvCacheGb = calculateKvCacheGb(model, contextLength, kvDtype);

  return QUANT_SPECS.map((quant) => {
    const weightsBytes = (model.totalParamsB * 1e9 * quant.bitsPerWeight) / 8;
    const weightsGb = weightsBytes / BYTES_PER_GIB;
    const overheadGb = calculateOverheadGb(weightsGb, contextLength);
    const totalVramGb = weightsGb + kvCacheGb + overheadGb;
    const vramUsagePercent = (totalVramGb / Math.max(0.1, usableVramGb)) * 100;

    // Active bytes read per generated token (MoE-aware!)
    const activeWeightBytes = (model.activeParamsB * 1e9 * quant.bitsPerWeight) / 8;
    const activeWeightGb = activeWeightBytes / BYTES_PER_GIB;
    // Assume ~35% average context occupancy during interactive generation for KV read
    const activeReadGb = activeWeightGb + kvCacheGb * 0.35;

    const bwEfficiency = hardware.unifiedMemory ? 0.74 : 0.7;

    let verdict: FitVerdict;
    let statusColor: 'green' | 'yellow' | 'red';
    let statusLabel: string;
    let statusDetail: string;
    let offloadPercent = 0;
    let estTokensPerSec = 0;

    if (totalVramGb <= usableVramGb * 0.9) {
      verdict = 'FIT';
      statusColor = 'green';
      statusLabel = 'Full GPU Fit';
      statusDetail = `Runs 100% on ${hardware.unifiedMemory ? 'Unified GPU' : 'VRAM'} with ${(
        usableVramGb - totalVramGb
      ).toFixed(1)} GB headroom`;
      estTokensPerSec = (totalBandwidthGbS * bwEfficiency) / Math.max(0.05, activeReadGb);
    } else if (totalVramGb <= usableVramGb) {
      verdict = 'TIGHT';
      statusColor = 'yellow';
      statusLabel = 'Tight VRAM Fit';
      statusDetail = `Fits in VRAM (${(usableVramGb - totalVramGb).toFixed(
        1
      )} GB left) — close background GPU apps`;
      estTokensPerSec =
        ((totalBandwidthGbS * bwEfficiency) / Math.max(0.05, activeReadGb)) * 0.94;
    } else if (!hardware.unifiedMemory && totalVramGb <= usableVramGb + usableOffloadRamGb) {
      verdict = 'OFFLOAD';
      statusColor = 'yellow';
      const overflowGb = totalVramGb - usableVramGb;
      offloadPercent = Math.min(95, Math.max(5, Math.round((overflowGb / weightsGb) * 100)));
      statusLabel = `Partial Offload (${offloadPercent}% RAM)`;
      statusDetail = `Splits layers across GPU + ${overflowGb.toFixed(1)} GB System RAM`;

      const gpuFraction = Math.max(0.05, 1 - offloadPercent / 100);
      const ramFraction = 1 - gpuFraction;
      // Time per token = GPU active read time + RAM active read time (PCIe + DDR5 bottleneck)
      const gpuTime = (activeReadGb * gpuFraction) / (totalBandwidthGbS * bwEfficiency);
      const ramTime = (activeReadGb * ramFraction) / (SYSTEM_RAM_BANDWIDTH_GB_S * 0.65);
      estTokensPerSec = 1 / Math.max(0.001, gpuTime + ramTime);
    } else {
      verdict = 'NO_FIT';
      statusColor = 'red';
      statusLabel = 'Out of Memory';
      const deficit = totalVramGb - (usableVramGb + usableOffloadRamGb);
      statusDetail = hardware.unifiedMemory
        ? `Exceeds usable Unified Memory by ${deficit.toFixed(1)} GB`
        : `Exceeds VRAM + usable RAM by ${deficit.toFixed(1)} GB`;
      estTokensPerSec = 0;
    }

    // Clamp unrealistic extreme speeds on tiny models due to kernel launch latency
    if (estTokensPerSec > 380) {
      estTokensPerSec = 380;
    }

    return {
      quant,
      weightsGb,
      kvCacheGb,
      overheadGb,
      totalVramGb,
      usableVramGb,
      vramUsagePercent,
      verdict,
      statusColor,
      statusLabel,
      statusDetail,
      estTokensPerSec,
      offloadPercent,
    };
  });
}

/**
 * Picks the highest-quality quantization that fits cleanly (or best partial offload).
 */
export function getRecommendedQuant(results: QuantCalculation[]): QuantCalculation {
  const fullFit = results.find((r) => r.verdict === 'FIT');
  if (fullFit) return fullFit;

  const tightFit = results.find((r) => r.verdict === 'TIGHT');
  if (tightFit) return tightFit;

  const offload = results.find((r) => r.verdict === 'OFFLOAD');
  if (offload) return offload;

  // Fallback to Q4_K_M if nothing fits
  return results.find((r) => r.quant.id === 'Q4_K_M') ?? results[0];
}

/**
 * Generates ready-to-copy 1-click commands for Ollama, llama.cpp, vLLM, and Transformers.
 */
export function buildRunCommands(
  model: ModelSpec,
  selectedQuant: QuantCalculation,
  contextLength: ContextLength,
  gpuCount: number
): RunCommandSet {
  const quantId: QuantId = selectedQuant.quant.id;
  const repoId = model.repoId;
  const ollamaModel = model.ollamaTag
    ? quantId === 'Q4_K_M'
      ? model.ollamaTag
      : `${model.ollamaTag.split(':')[0]}:${model.ollamaTag.split(':')[1] ?? 'latest'}`
    : `hf.co/${repoId}:${quantId}`;

  const gpuLayersFlag =
    selectedQuant.verdict === 'OFFLOAD'
      ? Math.max(
          1,
          Math.round(model.numHiddenLayers * (1 - selectedQuant.offloadPercent / 100))
        )
      : 999;

  const tpFlag = gpuCount > 1 ? ` --tensor-parallel-size ${gpuCount}` : '';
  const vllmQuantFlag =
    quantId === 'FP16'
      ? ' --dtype float16'
      : quantId === 'Q8_0'
      ? ' --quantization fp8'
      : ' --quantization bitsandbytes --load-format bitsandbytes';

  const ollama = model.ollamaTag
    ? `# Run with Ollama (auto-manages quantization & GPU layers)\nollama run ${ollamaModel}`
    : `# Pull GGUF directly from Hugging Face via Ollama\nollama run hf.co/${repoId}:${quantId}`;

  const llamaCpp = `# Run with llama.cpp server (OpenAI-compatible API on :8080)\nllama-server -hf ${repoId}:${quantId} \\\n  --ctx-size ${contextLength} \\\n  --n-gpu-layers ${gpuLayersFlag} \\\n  --flash-attn --port 8080`;

  const vllm = `# Serve high-throughput API with vLLM\nvllm serve ${repoId}${tpFlag}${vllmQuantFlag} \\\n  --max-model-len ${Math.min(contextLength, model.maxPositionEmbeddings)} \\\n  --gpu-memory-utilization 0.90`;

  const load4Bit = quantId === 'Q4_K_M' || quantId === 'Q3_K_M';
  const load8Bit = quantId === 'Q8_0' || quantId === 'Q6_K';
  const quantSnippet = load4Bit
    ? `\n    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),`
    : load8Bit
    ? `\n    quantization_config=BitsAndBytesConfig(load_in_8bit=True),`
    : `\n    torch_dtype=torch.bfloat16,`;

  const transformers = `import torch
from transformers import AutoModelForCausalLM, AutoTokenizer${
    load4Bit || load8Bit ? ', BitsAndBytesConfig' : ''
  }

model_id = "${repoId}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",${quantSnippet}
)

inputs = tokenizer("Explain quantum computing simply:", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))`;

  return { ollama, llamaCpp, vllm, transformers };
}
