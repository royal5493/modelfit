export type HardwareVendor = 'NVIDIA' | 'AMD' | 'Apple' | 'Custom';
export type HardwareCategory =
  | 'NVIDIA Desktop'
  | 'NVIDIA Laptop'
  | 'NVIDIA Workstation / DC'
  | 'AMD Radeon'
  | 'Apple Silicon'
  | 'Custom';

export type ModelCategory =
  | 'Coding'
  | 'Reasoning'
  | 'Chat'
  | 'Vision'
  | 'MoE'
  | 'Lightweight';

export type AppMode = 'checker' | 'reverse' | 'finetune' | 'cluster' | 'benchmarks';

export interface HardwareProfile {
  id: string;
  name: string;
  vendor: HardwareVendor;
  category: HardwareCategory;
  vramGb: number;
  bandwidthGbS: number;
  unifiedMemory: boolean;
  /** Fraction of unified memory typically allocatable to GPU (e.g., 0.75 on macOS) */
  usableRatio?: number;
  tdpWatts?: number;
  arch?: string;
}

export interface ModelSpec {
  id: string;
  name: string;
  provider: string;
  repoId: string;
  totalParamsB: number;
  activeParamsB: number;
  hiddenSize: number;
  numHiddenLayers: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  headDim: number;
  vocabSize: number;
  intermediateSize: number;
  maxPositionEmbeddings: number;
  numLocalExperts?: number;
  numExpertsPerTok?: number;
  kvLoraRank?: number;
  qkRopeHeadDim?: number;
  architecture?: string;
  categories?: ModelCategory[];
  tags?: string[];
  ollamaTag?: string;
  isLiveFetched?: boolean;
}

export type QuantId = 'FP16' | 'Q8_0' | 'Q6_K' | 'Q4_K_M' | 'Q3_K_M';

export interface QuantSpec {
  id: QuantId;
  label: string;
  bitsPerWeight: number;
  qualityNote: string;
  qualityScore: number; // 1-100
}

export type FitVerdict = 'FIT' | 'TIGHT' | 'OFFLOAD' | 'NO_FIT';

export type ContextLength = 4096 | 16384 | 32768 | 131072;
export type KvCacheDtype = 'FP16' | 'Q8_0';

export interface QuantCalculation {
  quant: QuantSpec;
  weightsGb: number;
  kvCacheGb: number;
  overheadGb: number;
  totalVramGb: number;
  usableVramGb: number;
  vramUsagePercent: number;
  verdict: FitVerdict;
  statusColor: 'green' | 'yellow' | 'red';
  statusLabel: string;
  statusDetail: string;
  estTokensPerSec: number;
  offloadPercent: number;
  gpuLayers: number;
  totalLayers: number;
  ramOffloadGb: number;
  layerSplitLabel: string;
  effectiveBandwidthGbS: number;
}

export interface RankedModelResult {
  model: ModelSpec;
  bestQuant: QuantCalculation;
  allQuants: QuantCalculation[];
  score: number;
  fitTier: 'FULL_GPU' | 'HYBRID' | 'NO_FIT';
}

export interface RunCommandSet {
  ollama: string;
  llamaCpp: string;
  vllm: string;
  transformers: string;
}

// ===================== Multi-GPU & Cluster Planner =====================
export type InterconnectType = 'nvlink' | 'pcie' | 'thunderbolt';

export interface ClusterConfig {
  mode: 'discrete' | 'apple-cluster';
  hardware: HardwareProfile;
  nodeCount: 1 | 2 | 4 | 8;
  interconnect: InterconnectType;
  model: ModelSpec;
  quantId: QuantId;
  contextLength: ContextLength;
  kvDtype: KvCacheDtype;
}

export interface ClusterCalculation {
  nodeCount: number;
  pooledRawVramGb: number;
  pooledUsableVramGb: number;
  perGpuVramGb: number;
  perGpuUsableVramGb: number;
  perGpuLoadGb: number;
  perGpuUsagePercent: number;
  scalingEfficiency: number; // e.g., 0.92 NVLink, 0.78 PCIe, 0.82 TB5
  aggregateBandwidthGbS: number;
  effectiveBandwidthGbS: number;
  weightsGb: number;
  kvCacheGb: number;
  overheadGb: number;
  totalMemoryGb: number;
  verdict: FitVerdict;
  statusColor: 'green' | 'yellow' | 'red';
  statusLabel: string;
  statusDetail: string;
  estTokensPerSec: number;
  totalTdpWatts: number;
  commands: {
    vllm: string;
    llamaServer: string;
    distributed: string;
  };
}

// ===================== Fine-Tuning / LoRA / QLoRA =====================
export type FineTuneMethod = 'qlora' | 'lora' | 'full';
export type FineTuneOptimizer = 'adamw_8bit' | 'adamw_fp32' | 'sgd_lion';
export type TargetModulesScope = 'qv' | 'all-linear';
export type LoraRank = 8 | 16 | 32 | 64 | 128;

export interface FineTuneInput {
  model: ModelSpec;
  usableVramGb: number;
  method: FineTuneMethod;
  optimizer: FineTuneOptimizer;
  loraRank: LoraRank;
  targetModules: TargetModulesScope;
  microBatchSize: number;
  seqLength: number;
  gradientCheckpointing: boolean;
}

export interface FineTuneBreakdown {
  weightsGb: number;
  gradientsGb: number;
  optimizerGb: number;
  activationsGb: number;
  activationsNoCkptGb: number;
  activationSavingsGb: number;
  cudaOverheadGb: number;
  totalVramGb: number;
  usableVramGb: number;
  vramUsagePercent: number;
  trainableParamsM: number;
  trainablePercent: number;
  verdict: 'FIT' | 'TIGHT' | 'NO_FIT';
  statusColor: 'green' | 'yellow' | 'red';
  statusLabel: string;
  statusDetail: string;
  snippets: {
    unsloth: string;
    trl: string;
    axolotl: string;
  };
}

// ===================== Crowdsourced Benchmarks =====================
export type BenchmarkRuntime = 'llama.cpp' | 'Ollama' | 'vLLM' | 'MLX' | 'ModelFit CLI';

export interface BenchmarkEntry {
  id: string;
  gpuName: string;
  vendor: HardwareVendor;
  vramGb: number;
  systemRamGb: number;
  modelName: string;
  repoId: string;
  quant: QuantId;
  contextLength: number;
  runtime: BenchmarkRuntime;
  tokensPerSec: number;
  promptTokPerSec?: number;
  measuredBandwidthGbS?: number;
  os: string;
  submittedAt: string;
  isLocalImport?: boolean;
  notes?: string;
}
