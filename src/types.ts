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

export type AppMode = 'checker' | 'reverse';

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
