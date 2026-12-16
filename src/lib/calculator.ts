import {
  ClusterCalculation,
  ClusterConfig,
  ContextLength,
  FitVerdict,
  HardwareProfile,
  InterconnectType,
  KvCacheDtype,
  ModelSpec,
  QuantCalculation,
  QuantId,
  QuantSpec,
  RankedModelResult,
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
/** Typical dual-channel DDR5 peak bandwidth (~60 GB/s) */
const SYSTEM_RAM_BANDWIDTH_GB_S = 60;
/** Effective sustained CPU memory bandwidth ratio during matvec */
const SYSTEM_RAM_EFFICIENCY = 0.62;
/** PCIe activation handoff latency penalty per token during hybrid GPU+CPU split (seconds) */
const HYBRID_PCIE_OVERHEAD_SEC = 0.004;

function safeNonNegative(value: number, fallback = 0): number {
  return Number.isFinite(value) && value >= 0 ? value : fallback;
}

function safePositive(value: number, fallback: number): number {
  return Number.isFinite(value) && value > 0 ? value : fallback;
}

/**
 * Computes KV Cache memory in GB (GiB), respecting GQA (num_key_value_heads)
 * and DeepSeek Multi-Head Latent Attention (MLA) when kvLoraRank is present.
 */
export function calculateKvCacheGb(
  model: ModelSpec,
  contextLength: number,
  kvDtype: KvCacheDtype = 'FP16'
): number {
  const safeCtx = safeNonNegative(contextLength, 0);
  if (safeCtx === 0) return 0;

  const bytesPerElem = kvDtype === 'FP16' ? 2 : 1;
  const safeLayers = Math.max(1, safePositive(model.numHiddenLayers, 1));

  // DeepSeek V3 / R1 Multi-Head Latent Attention (MLA) compressed KV cache
  if (model.kvLoraRank && Number.isFinite(model.kvLoraRank) && model.kvLoraRank > 0) {
    const qkRope = safeNonNegative(model.qkRopeHeadDim ?? 64, 64);
    const totalBytes =
      safeLayers *
      (model.kvLoraRank + qkRope) *
      safeCtx *
      bytesPerElem;
    return totalBytes / BYTES_PER_GIB;
  }

  // Standard MHA / GQA / MQA formula:
  // 2 (K and V) * L * n_kv_heads * head_dim * ctx * bytes_per_elem
  const safeAttnHeads = Math.max(1, safePositive(model.numAttentionHeads, 1));
  const safeKvHeads = Math.max(1, safePositive(model.numKeyValueHeads, safeAttnHeads));
  const safeHidden = Math.max(1, safePositive(model.hiddenSize, 4096));
  const headDim =
    model.headDim && Number.isFinite(model.headDim) && model.headDim > 0
      ? model.headDim
      : Math.max(1, Math.round(safeHidden / safeAttnHeads));
  const totalBytes =
    2 *
    safeLayers *
    safeKvHeads *
    headDim *
    safeCtx *
    bytesPerElem;

  return totalBytes / BYTES_PER_GIB;
}

/**
 * Computes runtime CUDA/Metal context, compute graph buffers, and activation overhead in GB.
 */
export function calculateOverheadGb(weightsGb: number, contextLength: number): number {
  const safeWeights = safeNonNegative(weightsGb, 0);
  const safeCtx = safeNonNegative(contextLength, 0);
  const baseRuntime = 0.5;
  const activationScale = Math.min(2.4, 0.045 * safeWeights + (safeCtx / 131072) * 0.45);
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
 * Calculates fit matrix for all 5 quantization tiers with exact GPU layer split
 * and realistic DDR5 vs GPU VRAM bandwidth-based tokens/sec modeling.
 */
export function calculateFitMatrix(opts: ComputeOptions): QuantCalculation[] {
  const { model, hardware, gpuCount, systemRamGb, contextLength, kvDtype } = opts;

  const safeGpuCount = Math.max(1, Math.floor(safePositive(gpuCount, 1)));
  const effectiveGpuCount = hardware.unifiedMemory ? 1 : safeGpuCount;
  const safeVramGb = safeNonNegative(hardware.vramGb, 0);
  const safeBandwidthGbS = safeNonNegative(hardware.bandwidthGbS, 0);
  const safeSystemRamGb = safeNonNegative(systemRamGb, 0);
  const safeContextLength = Math.max(1, Math.floor(safePositive(contextLength, 4096)));

  const totalRawVramGb = safeVramGb * effectiveGpuCount;
  const usableRatio = hardware.unifiedMemory
    ? Math.min(1, safePositive(hardware.usableRatio ?? 0.75, 0.75))
    : 0.96;
  const usableVramGb = totalRawVramGb * usableRatio;

  // Multi-GPU scaling has slight tensor-parallel communication overhead
  const multiGpuEfficiency =
    effectiveGpuCount === 1 ? 1.0 : effectiveGpuCount === 2 ? 0.88 : 0.8;
  const totalBandwidthGbS = safeBandwidthGbS * effectiveGpuCount * multiGpuEfficiency;

  // Usable system RAM for CPU/RAM layer offloading (discrete GPUs & CPU-only laptops)
  const usableOffloadRamGb = hardware.unifiedMemory ? 0 : safeSystemRamGb * 0.72;

  const kvCacheGb = calculateKvCacheGb(model, safeContextLength, kvDtype);
  const totalLayers = Math.max(1, Math.floor(safePositive(model.numHiddenLayers, 1)));
  const safeTotalParamsB = safePositive(model.totalParamsB, 0.1);
  const safeActiveParamsB = Math.min(
    safeTotalParamsB,
    safePositive(model.activeParamsB, safeTotalParamsB)
  );
  const bwEfficiency = hardware.unifiedMemory ? 0.74 : 0.7;
  const effectiveGpuBw = totalBandwidthGbS * bwEfficiency;
  const effectiveRamBw = SYSTEM_RAM_BANDWIDTH_GB_S * SYSTEM_RAM_EFFICIENCY;

  return QUANT_SPECS.map((quant) => {
    const weightsBytes = (safeTotalParamsB * 1e9 * quant.bitsPerWeight) / 8;
    const weightsGb = weightsBytes / BYTES_PER_GIB;
    const overheadGb = calculateOverheadGb(weightsGb, safeContextLength);
    const totalVramGb = weightsGb + kvCacheGb + overheadGb;
    const vramUsagePercent =
      usableVramGb > 0 ? (totalVramGb / usableVramGb) * 100 : 100;

    // Active bytes read per generated token (MoE-aware!)
    const activeWeightBytes = (safeActiveParamsB * 1e9 * quant.bitsPerWeight) / 8;
    const activeWeightGb = activeWeightBytes / BYTES_PER_GIB;
    // Assume ~35% average context occupancy during interactive generation for KV read
    const activeReadGb = activeWeightGb + kvCacheGb * 0.35;

    let verdict: FitVerdict;
    let statusColor: 'green' | 'yellow' | 'red';
    let statusLabel: string;
    let statusDetail: string;
    let offloadPercent = 0;
    let estTokensPerSec = 0;
    let gpuLayers = totalLayers;
    let ramOffloadGb = 0;
    let layerSplitLabel = '';
    let effectiveBandwidthGbS = effectiveGpuBw;

    if (usableVramGb > 0 && totalVramGb <= usableVramGb * 0.9) {
      verdict = 'FIT';
      statusColor = 'green';
      statusLabel = 'Full GPU Fit';
      gpuLayers = totalLayers;
      estTokensPerSec = effectiveGpuBw / Math.max(0.05, activeReadGb);
      statusDetail = `Runs 100% on ${hardware.unifiedMemory ? 'Unified GPU' : 'VRAM'} (${totalLayers}/${totalLayers} layers) with ${(
        usableVramGb - totalVramGb
      ).toFixed(1)} GB headroom`;
      layerSplitLabel = `${totalLayers}/${totalLayers} layers on GPU`;
    } else if (usableVramGb > 0 && totalVramGb <= usableVramGb) {
      verdict = 'TIGHT';
      statusColor = 'yellow';
      statusLabel = 'Tight VRAM Fit';
      gpuLayers = totalLayers;
      estTokensPerSec = (effectiveGpuBw / Math.max(0.05, activeReadGb)) * 0.94;
      effectiveBandwidthGbS = effectiveGpuBw * 0.94;
      statusDetail = `Fits in VRAM (${totalLayers}/${totalLayers} layers, ${(
        usableVramGb - totalVramGb
      ).toFixed(1)} GB left) — close background GPU apps`;
      layerSplitLabel = `${totalLayers}/${totalLayers} layers on GPU`;
    } else if (!hardware.unifiedMemory && totalVramGb <= usableVramGb + usableOffloadRamGb) {
      verdict = 'OFFLOAD';
      statusColor = 'yellow';
      ramOffloadGb = Math.max(0.1, totalVramGb - usableVramGb);

      // Exact layer split: each layer holds its share of weights + KV cache
      const availableForLayers = Math.max(0, usableVramGb - overheadGb);
      const memPerLayer = Math.max(0.01, (weightsGb + kvCacheGb) / totalLayers);
      gpuLayers =
        usableVramGb > overheadGb
          ? Math.max(0, Math.min(totalLayers - 1, Math.floor(availableForLayers / memPerLayer)))
          : 0;
      const ramLayers = totalLayers - gpuLayers;
      const gpuFraction = gpuLayers / totalLayers;
      const ramFraction = ramLayers / totalLayers;
      offloadPercent = Math.min(100, Math.max(1, Math.round(ramFraction * 100)));

      // Hybrid bandwidth model: GPU active bytes @ VRAM BW + RAM active bytes @ DDR5 BW + PCIe sync
      const gpuTime =
        gpuFraction > 0 ? (activeReadGb * gpuFraction) / Math.max(1, effectiveGpuBw) : 0;
      const ramTime = (activeReadGb * ramFraction) / Math.max(1, effectiveRamBw);
      const pciePenalty = gpuLayers > 0 && ramLayers > 0 ? HYBRID_PCIE_OVERHEAD_SEC : 0;
      const totalTokenTime = Math.max(0.001, gpuTime + ramTime + pciePenalty);
      estTokensPerSec = 1 / totalTokenTime;
      effectiveBandwidthGbS = activeReadGb / totalTokenTime;

      statusLabel =
        gpuLayers > 0
          ? `Hybrid (${gpuLayers}/${totalLayers} GPU)`
          : 'CPU / RAM Only';
      statusDetail =
        gpuLayers > 0
          ? `${gpuLayers}/${totalLayers} layers on GPU + ${ramOffloadGb.toFixed(
              1
            )} GB in DDR5 RAM (~${estTokensPerSec.toFixed(1)} tok/s)`
          : `All ${totalLayers} layers in System RAM (${ramOffloadGb.toFixed(1)} GB)`;
      layerSplitLabel = `${gpuLayers}/${totalLayers} layers on GPU · ~${estTokensPerSec.toFixed(
        1
      )} tok/s`;
    } else {
      verdict = 'NO_FIT';
      statusColor = 'red';
      statusLabel = 'Out of Memory';
      gpuLayers = 0;
      ramOffloadGb = 0;
      const deficit = totalVramGb - (usableVramGb + usableOffloadRamGb);
      statusDetail = hardware.unifiedMemory
        ? `Exceeds usable Unified Memory by ${deficit.toFixed(1)} GB`
        : `Exceeds VRAM + usable RAM by ${deficit.toFixed(1)} GB`;
      estTokensPerSec = 0;
      effectiveBandwidthGbS = 0;
      layerSplitLabel = 'Exceeds VRAM + RAM';
    }

    // Clamp unrealistic extreme speeds on tiny models due to kernel launch latency
    if (estTokensPerSec > 380) {
      estTokensPerSec = 380;
    }

    if (verdict === 'FIT' || verdict === 'TIGHT') {
      layerSplitLabel = `${totalLayers}/${totalLayers} layers on GPU · ~${estTokensPerSec.toFixed(
        1
      )} tok/s`;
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
      gpuLayers,
      totalLayers,
      ramOffloadGb,
      layerSplitLabel,
      effectiveBandwidthGbS,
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

  const q4Offload = results.find((r) => r.verdict === 'OFFLOAD' && r.quant.id === 'Q4_K_M');
  if (q4Offload) return q4Offload;

  const offload = results.find((r) => r.verdict === 'OFFLOAD');
  if (offload) return offload;

  // Fallback to Q4_K_M if nothing fits
  return results.find((r) => r.quant.id === 'Q4_K_M') ?? results[0];
}

/**
 * Reverse Search: Ranks all models in the catalog for a user's hardware configuration.
 */
export function rankModelsForHardware(
  models: ModelSpec[],
  opts: Omit<ComputeOptions, 'model'>
): RankedModelResult[] {
  return models
    .map((model) => {
      const allQuants = calculateFitMatrix({ ...opts, model });
      const bestQuant = getRecommendedQuant(allQuants);

      const fitTier: RankedModelResult['fitTier'] =
        bestQuant.verdict === 'FIT' || bestQuant.verdict === 'TIGHT'
          ? 'FULL_GPU'
          : bestQuant.verdict === 'OFFLOAD'
          ? 'HYBRID'
          : 'NO_FIT';

      let score = 0;
      if (fitTier !== 'NO_FIT') {
        const tierBase =
          bestQuant.verdict === 'FIT'
            ? 1000
            : bestQuant.verdict === 'TIGHT'
            ? 920
            : 420;
        const paramScore = Math.log2(1 + model.totalParamsB) * 42;
        const qualityBonus = (bestQuant.quant.qualityScore - 70) * 2.5;
        const speedBonus = Math.min(
          200,
          Math.log2(1 + bestQuant.estTokensPerSec) * 34
        );
        const slowPenalty = bestQuant.estTokensPerSec < 5 ? -140 : 0;
        score = tierBase + paramScore + qualityBonus + speedBonus + slowPenalty;
      }

      return {
        model,
        bestQuant,
        allQuants,
        score,
        fitTier,
      };
    })
    .sort((a, b) => b.score - a.score);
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
      ? selectedQuant.gpuLayers
      : selectedQuant.usableVramGb <= 0
      ? 0
      : 999;

  const safeGpuCount = Math.max(1, Math.floor(safePositive(gpuCount, 1)));
  const tpFlag = safeGpuCount > 1 ? ` --tensor-parallel-size ${safeGpuCount}` : '';
  const vllmQuantFlag =
    quantId === 'FP16'
      ? ' --dtype float16'
      : quantId === 'Q8_0'
      ? ' --quantization fp8'
      : ' --quantization bitsandbytes --load-format bitsandbytes';

  const safeMaxPos = Math.max(512, safePositive(model.maxPositionEmbeddings, 32768));
  const safeCtx = Math.max(512, safePositive(contextLength, 4096));

  const ollama = model.ollamaTag
    ? `# Run with Ollama (auto-manages quantization & GPU layers)\nollama run ${ollamaModel}`
    : `# Pull GGUF directly from Hugging Face via Ollama\nollama run hf.co/${repoId}:${quantId}`;

  const llamaCpp = `# Run with llama.cpp server (${selectedQuant.gpuLayers}/${selectedQuant.totalLayers} GPU layers, OpenAI-compatible API on :8080)\nllama-server -hf ${repoId}:${quantId} \\\n  --ctx-size ${safeCtx} \\\n  --n-gpu-layers ${gpuLayersFlag} \\\n  --flash-attn --port 8080`;

  const vllm = `# Serve high-throughput API with vLLM\nvllm serve ${repoId}${tpFlag}${vllmQuantFlag} \\\n  --max-model-len ${Math.min(safeCtx, safeMaxPos)} \\\n  --gpu-memory-utilization 0.90`;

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

/**
 * Computes Multi-GPU & Apple Mac Studio Cluster pooled VRAM, tensor-parallel scaling
 * efficiency (NVLink ~0.92 vs PCIe ~0.78 vs Thunderbolt ~0.82), aggregate memory bandwidth,
 * and generates exact multi-GPU vLLM, llama-server, and distributed launch commands.
 */
export function calculateClusterFit(config: ClusterConfig): ClusterCalculation {
  const { mode, hardware, nodeCount, interconnect, model, quantId, contextLength, kvDtype } =
    config;

  const safeNodeCount = Math.max(1, Math.floor(safePositive(nodeCount, 1)));
  const quant = QUANT_SPECS.find((q) => q.id === quantId) ?? QUANT_SPECS[3];
  const isAppleCluster = mode === 'apple-cluster' || hardware.unifiedMemory;

  const usableRatio = isAppleCluster
    ? Math.min(1, safePositive(hardware.usableRatio ?? 0.75, 0.75))
    : 0.96;
  const perGpuVramGb = safeNonNegative(hardware.vramGb, 0);
  const perGpuUsableVramGb = perGpuVramGb * usableRatio;
  const pooledRawVramGb = perGpuVramGb * safeNodeCount;
  const pooledUsableVramGb = perGpuUsableVramGb * safeNodeCount;

  // Tensor-parallel scaling efficiency accounting for interconnect overhead per GPU
  // NVLink ~0.92 per-GPU scaling vs PCIe ~0.78 vs Thunderbolt 5 / RDMA ~0.82
  const perHopFactor: Record<InterconnectType, number> = {
    nvlink: 0.92,
    pcie: 0.78,
    thunderbolt: 0.82,
  };

  let scalingEfficiency = 1.0;
  if (safeNodeCount > 1) {
    const baseEff = perHopFactor[interconnect] ?? 0.78;
    // Slight logarithmic communication penalty at 4x and 8x nodes
    const topoPenalty = safeNodeCount === 2 ? 1.0 : safeNodeCount <= 4 ? 0.96 : 0.91;
    scalingEfficiency = Number((baseEff * topoPenalty).toFixed(3));
  }

  const safeBandwidthGbS = safeNonNegative(hardware.bandwidthGbS, 0);
  const aggregateBandwidthGbS = safeBandwidthGbS * safeNodeCount * scalingEfficiency;
  const bwEfficiency = isAppleCluster ? 0.74 : 0.7;
  const effectiveBandwidthGbS = aggregateBandwidthGbS * bwEfficiency;

  const safeTotalParamsB = safePositive(model.totalParamsB, 0.1);
  const safeActiveParamsB = Math.min(
    safeTotalParamsB,
    safePositive(model.activeParamsB, safeTotalParamsB)
  );
  const safeContextLength = Math.max(1, Math.floor(safePositive(contextLength, 4096)));

  const weightsBytes = (safeTotalParamsB * 1e9 * quant.bitsPerWeight) / 8;
  const weightsGb = weightsBytes / BYTES_PER_GIB;
  const kvCacheGb = calculateKvCacheGb(model, safeContextLength, kvDtype);
  // Multi-GPU adds small NCCL / all-reduce communication buffer overhead per GPU
  const commOverheadGb = safeNodeCount > 1 ? 0.25 * safeNodeCount : 0;
  const overheadGb = calculateOverheadGb(weightsGb, safeContextLength) + commOverheadGb;
  const totalMemoryGb = weightsGb + kvCacheGb + overheadGb;

  const perGpuLoadGb = totalMemoryGb / safeNodeCount;
  const perGpuUsagePercent =
    perGpuUsableVramGb > 0 ? (perGpuLoadGb / perGpuUsableVramGb) * 100 : 100;

  // Active bytes read per generated token (MoE-aware)
  const activeWeightBytes = (safeActiveParamsB * 1e9 * quant.bitsPerWeight) / 8;
  const activeWeightGb = activeWeightBytes / BYTES_PER_GIB;
  const activeReadGb = activeWeightGb + kvCacheGb * 0.35;

  let verdict: FitVerdict;
  let statusColor: 'green' | 'yellow' | 'red';
  let statusLabel: string;
  let statusDetail: string;
  let estTokensPerSec = 0;

  if (pooledUsableVramGb > 0 && totalMemoryGb <= pooledUsableVramGb * 0.9) {
    verdict = 'FIT';
    statusColor = 'green';
    statusLabel = `Fits ${safeNodeCount}× Cluster`;
    estTokensPerSec = effectiveBandwidthGbS / Math.max(0.05, activeReadGb);
    statusDetail = `${perGpuLoadGb.toFixed(1)} GB / ${perGpuUsableVramGb.toFixed(
      1
    )} GB usable per ${isAppleCluster ? 'node' : 'GPU'} (${(
      pooledUsableVramGb - totalMemoryGb
    ).toFixed(1)} GB pooled headroom)`;
  } else if (pooledUsableVramGb > 0 && totalMemoryGb <= pooledUsableVramGb) {
    verdict = 'TIGHT';
    statusColor = 'yellow';
    statusLabel = 'Tight Cluster Fit';
    estTokensPerSec = (effectiveBandwidthGbS / Math.max(0.05, activeReadGb)) * 0.93;
    statusDetail = `${perGpuLoadGb.toFixed(1)} GB per ${
      isAppleCluster ? 'node' : 'GPU'
    } — ${(pooledUsableVramGb - totalMemoryGb).toFixed(
      1
    )} GB headroom remaining; consider Q8_0 KV cache`;
  } else {
    verdict = 'NO_FIT';
    statusColor = 'red';
    statusLabel = 'Exceeds Pooled VRAM';
    const deficit = Math.max(0, totalMemoryGb - pooledUsableVramGb);
    statusDetail = `Needs ${deficit.toFixed(1)} GB more pooled VRAM — add more ${
      isAppleCluster ? 'Mac Studio nodes' : 'GPUs'
    } or drop quantization`;
    estTokensPerSec = 0;
  }

  if (estTokensPerSec > 480) {
    estTokensPerSec = 480;
  }

  const totalTdpWatts = (hardware.tdpWatts ?? (isAppleCluster ? 140 : 300)) * safeNodeCount;

  // Generate exact multi-GPU commands
  const splitRatio = Array.from({ length: safeNodeCount }, () => '1').join(',');
  const safeMaxPos = Math.max(512, safePositive(model.maxPositionEmbeddings, 32768));
  const vllmQuantFlag =
    quantId === 'FP16'
      ? ' --dtype bfloat16'
      : quantId === 'Q8_0'
      ? ' --quantization fp8'
      : ' --quantization bitsandbytes --load-format bitsandbytes';
  const ncclHint =
    !isAppleCluster && safeNodeCount > 1 && interconnect === 'pcie'
      ? 'NCCL_P2P_DISABLE=0 NCCL_IB_DISABLE=1 '
      : '';

  const vllm = isAppleCluster
    ? `# vLLM is CUDA/ROCm-focused; on Apple Silicon clusters use MLX Distributed or llama.cpp RPC below.\n# Equivalent Linux CUDA command for ${safeNodeCount}x TP:\nvllm serve ${model.repoId} \\\n  --tensor-parallel-size ${safeNodeCount}${vllmQuantFlag} \\\n  --max-model-len ${Math.min(safeContextLength, safeMaxPos)} \\\n  --gpu-memory-utilization 0.90`
    : `# Multi-GPU Tensor Parallelism with vLLM (${safeNodeCount}× ${hardware.name}, ${interconnect.toUpperCase()})\n${ncclHint}vllm serve ${model.repoId} \\\n  --tensor-parallel-size ${safeNodeCount}${vllmQuantFlag} \\\n  --max-model-len ${Math.min(safeContextLength, safeMaxPos)} \\\n  --gpu-memory-utilization 0.90`;

  const llamaServer = isAppleCluster
    ? safeNodeCount === 1
      ? `# Single-node llama.cpp server on ${hardware.name}\nllama-server -hf ${model.repoId}:${quantId} \\\n  --ctx-size ${safeContextLength} \\\n  --n-gpu-layers 999 \\\n  --flash-attn --port 8080`
      : `# Distributed llama.cpp across ${safeNodeCount}× ${hardware.name} via RPC (Thunderbolt 5 / LAN)\n# On worker nodes 2..${safeNodeCount}: rpc-server --host 0.0.0.0 --port 50052\nllama-server -hf ${model.repoId}:${quantId} \\\n  --ctx-size ${safeContextLength} \\\n  --n-gpu-layers 999 \\\n  --tensor-split ${splitRatio} \\\n  --rpc ${Array.from({ length: safeNodeCount - 1 }, (_, i) => `10.0.0.${i + 2}:50052`).join(',')} \\\n  --flash-attn --port 8080`
    : safeNodeCount === 1
    ? `# Single-GPU llama-server (${hardware.name})\nllama-server -hf ${model.repoId}:${quantId} \\\n  --ctx-size ${safeContextLength} \\\n  --n-gpu-layers 999 \\\n  --flash-attn --port 8080`
    : `# Multi-GPU llama-server with balanced tensor split (${safeNodeCount}× ${hardware.name})\nllama-server -hf ${model.repoId}:${quantId} \\\n  --ctx-size ${safeContextLength} \\\n  --n-gpu-layers 999 \\\n  --split-mode ${interconnect === 'nvlink' ? 'row' : 'layer'} \\\n  --tensor-split ${splitRatio} \\\n  --flash-attn --port 8080`;

  const distributed = isAppleCluster
    ? safeNodeCount === 1
      ? `# Single-node MLX Server on ${hardware.name}\npython -m mlx_lm.server --model ${model.repoId} --port 8080`
      : `# Apple Silicon Cluster with MLX Distributed (JACCL / MPI over Thunderbolt 5)\nmlx.launch --hostfile hosts.json --backend ring \\\n  python -m mlx_lm.server --model ${model.repoId} --port 8080`
    : `# Alternative: SGLang Multi-GPU Server (${safeNodeCount}× TP)\npython3 -m sglang.launch_server \\\n  --model-path ${model.repoId} \\\n  --tp ${safeNodeCount} \\\n  --context-length ${Math.min(safeContextLength, safeMaxPos)} \\\n  --port 30000`;

  return {
    nodeCount: safeNodeCount,
    pooledRawVramGb,
    pooledUsableVramGb,
    perGpuVramGb,
    perGpuUsableVramGb,
    perGpuLoadGb,
    perGpuUsagePercent,
    scalingEfficiency,
    aggregateBandwidthGbS,
    effectiveBandwidthGbS,
    weightsGb,
    kvCacheGb,
    overheadGb,
    totalMemoryGb,
    verdict,
    statusColor,
    statusLabel,
    statusDetail,
    estTokensPerSec,
    totalTdpWatts,
    commands: {
      vllm,
      llamaServer,
      distributed,
    },
  };
}
