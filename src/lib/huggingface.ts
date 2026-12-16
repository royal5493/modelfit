import { ModelSpec } from '../types';

interface RawHFConfig {
  architectures?: string[];
  model_type?: string;
  hidden_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  head_dim?: number;
  vocab_size?: number;
  intermediate_size?: number;
  moe_intermediate_size?: number;
  max_position_embeddings?: number;
  num_local_experts?: number;
  n_routed_experts?: number;
  num_experts?: number;
  num_experts_per_tok?: number;
  n_shared_experts?: number;
  tie_word_embeddings?: boolean;
  kv_lora_rank?: number;
  qk_rope_head_dim?: number;
  // Multimodal nested text_config (e.g., Gemma 3, Llama 3.2 Vision, Qwen2-VL)
  text_config?: RawHFConfig;
}

const RESERVED_HF_PREFIXES = new Set([
  'datasets',
  'spaces',
  'docs',
  'blog',
  'models',
  'tasks',
  'settings',
  'organizations',
  'pricing',
  'enterprise',
  'chat',
  'papers',
  'collections',
  'posts',
  'login',
  'join',
  'api',
]);

/**
 * Extracts a clean "owner/repo" ID from either a raw repo ID or full Hugging Face URL.
 * Rejects non-model Hugging Face routes such as /datasets/..., /spaces/..., /docs/...
 */
export function parseHuggingFaceRepoId(input: string): string | null {
  const trimmed = input.trim();
  if (!trimmed) return null;

  // Match full URL: https://huggingface.co/owner/repo/...
  const urlMatch = trimmed.match(
    /(?:https?:\/\/)?(?:www\.)?huggingface\.co\/([a-zA-Z0-9._-]+)\/([a-zA-Z0-9._-]+)/i
  );
  if (urlMatch) {
    const owner = urlMatch[1];
    const repo = urlMatch[2].replace(/\.git$/, '');
    if (RESERVED_HF_PREFIXES.has(owner.toLowerCase())) return null;
    return `${owner}/${repo}`;
  }

  // Match bare owner/repo
  const repoMatch = trimmed.match(/^([a-zA-Z0-9._-]+)\/([a-zA-Z0-9._-]+)$/);
  if (repoMatch) {
    const owner = repoMatch[1];
    const repo = repoMatch[2].replace(/\.git$/, '');
    if (RESERVED_HF_PREFIXES.has(owner.toLowerCase())) return null;
    return `${owner}/${repo}`;
  }

  return null;
}

/**
 * Estimates total & active parameters (in Billions) directly from config.json architecture fields.
 */
function estimateParametersFromConfig(cfg: RawHFConfig): {
  totalParamsB: number;
  activeParamsB: number;
  numLocalExperts?: number;
  numExpertsPerTok?: number;
} {
  const h = cfg.hidden_size ?? 4096;
  const L = cfg.num_hidden_layers ?? 32;
  const nHeads = cfg.num_attention_heads ?? 32;
  const nKv = cfg.num_key_value_heads ?? nHeads;
  const headDim = cfg.head_dim ?? Math.round(h / Math.max(1, nHeads));
  const V = cfg.vocab_size ?? 32000;
  const inter = cfg.intermediate_size ?? h * 4;
  const moeInter = cfg.moe_intermediate_size ?? inter;

  const nExperts =
    cfg.num_local_experts ?? cfg.n_routed_experts ?? cfg.num_experts ?? 1;
  const kExperts = cfg.num_experts_per_tok ?? (nExperts > 1 ? 2 : 1);
  const nSharedExperts = cfg.n_shared_experts ?? 0;

  const tieEmb = cfg.tie_word_embeddings ?? false;
  const embeddingParams = V * h * (tieEmb ? 1 : 2);

  // Attention per layer: Q, K, V, O projections
  const attnParamsPerLayer =
    2 * h * (nHeads * headDim) + 2 * h * (nKv * headDim);

  // MLP per layer (SwiGLU / GeGLU uses 3 matrices: gate, up, down)
  let totalMlpPerLayer: number;
  let activeMlpPerLayer: number;

  if (nExperts > 1) {
    const expertParams = 3 * h * moeInter;
    const routerParams = h * nExperts;
    const sharedParams = nSharedExperts * 3 * h * moeInter;
    totalMlpPerLayer = nExperts * expertParams + routerParams + sharedParams;
    activeMlpPerLayer = kExperts * expertParams + routerParams + sharedParams;
  } else {
    totalMlpPerLayer = 3 * h * inter;
    activeMlpPerLayer = totalMlpPerLayer;
  }

  // LayerNorms (~2*h per layer + final norm)
  const normParams = (2 * L + 1) * h;

  const totalParams =
    embeddingParams + L * (attnParamsPerLayer + totalMlpPerLayer) + normParams;
  const activeParams =
    embeddingParams + L * (attnParamsPerLayer + activeMlpPerLayer) + normParams;

  return {
    totalParamsB: Number((totalParams / 1e9).toFixed(2)),
    activeParamsB: Number((activeParams / 1e9).toFixed(2)),
    numLocalExperts: nExperts > 1 ? nExperts : undefined,
    numExpertsPerTok: nExperts > 1 ? kExperts : undefined,
  };
}

/**
 * Fetches config.json directly from Hugging Face and constructs a ModelSpec.
 */
export async function fetchHuggingFaceModel(input: string): Promise<ModelSpec> {
  const repoId = parseHuggingFaceRepoId(input);
  if (!repoId) {
    throw new Error(
      'Invalid format. Paste a Hugging Face repo ID (e.g. Qwen/Qwen2.5-7B-Instruct) or full URL.'
    );
  }

  const configUrl = `https://huggingface.co/${repoId}/resolve/main/config.json`;
  const response = await fetch(configUrl, {
    headers: { Accept: 'application/json' },
  });

  if (response.status === 401 || response.status === 403) {
    throw new Error(
      `Repo "${repoId}" is gated on Hugging Face (requires HF token). Try one of our 28 pre-loaded models or an ungated mirror.`
    );
  }

  if (response.status === 404) {
    throw new Error(
      `Could not find config.json for "${repoId}". Verify the repo ID is spelled correctly and contains a transformers config.json.`
    );
  }

  if (!response.ok) {
    throw new Error(`Hugging Face returned HTTP ${response.status} for "${repoId}".`);
  }

  const raw: RawHFConfig = await response.json();
  // Support multimodal models (Gemma 3, Qwen2-VL, Llama Vision) that nest text_config
  const cfg: RawHFConfig = raw.text_config
    ? { ...raw, ...raw.text_config }
    : raw;

  if (!cfg.hidden_size || !cfg.num_hidden_layers) {
    throw new Error(
      `config.json for "${repoId}" does not contain standard transformer fields (hidden_size / num_hidden_layers).`
    );
  }

  const [provider, modelName] = repoId.split('/');
  const nHeads = cfg.num_attention_heads ?? 32;
  const nKv = cfg.num_key_value_heads ?? nHeads;
  const headDim = cfg.head_dim ?? Math.round(cfg.hidden_size / Math.max(1, nHeads));

  const { totalParamsB, activeParamsB, numLocalExperts, numExpertsPerTok } =
    estimateParametersFromConfig(cfg);

  const tags: string[] = ['Live HF'];
  if (numLocalExperts) {
    tags.push(`MoE ${numLocalExperts}x`);
    tags.push(`${activeParamsB}B Active`);
  } else if (nKv < nHeads) {
    const ratio = Math.round(nHeads / nKv);
    tags.push(`GQA ${ratio}:1`);
  } else {
    tags.push('MHA');
  }
  if (cfg.kv_lora_rank) {
    tags.push('MLA');
  }

  return {
    id: `hf-${repoId.toLowerCase().replace(/[^a-z0-9]/g, '-')}`,
    name: modelName.replace(/-/g, ' '),
    provider,
    repoId,
    totalParamsB,
    activeParamsB,
    hiddenSize: cfg.hidden_size,
    numHiddenLayers: cfg.num_hidden_layers,
    numAttentionHeads: nHeads,
    numKeyValueHeads: nKv,
    headDim,
    vocabSize: cfg.vocab_size ?? 32000,
    intermediateSize: cfg.intermediate_size ?? cfg.hidden_size * 4,
    maxPositionEmbeddings: cfg.max_position_embeddings ?? 32768,
    numLocalExperts,
    numExpertsPerTok,
    kvLoraRank: cfg.kv_lora_rank,
    qkRopeHeadDim: cfg.qk_rope_head_dim,
    architecture: raw.architectures?.[0] ?? cfg.model_type ?? 'Transformer',
    tags,
    isLiveFetched: true,
  };
}
