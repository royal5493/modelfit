import {
  FineTuneBreakdown,
  FineTuneInput,
  FineTuneMethod,
  FineTuneOptimizer,
  LoraRank,
  ModelSpec,
  TargetModulesScope,
} from '../types';

const BYTES_PER_GIB = 1024 ** 3;

export const LORA_RANKS: LoraRank[] = [8, 16, 32, 64, 128];
export const FINETUNE_SEQ_LENGTHS: number[] = [512, 1024, 2048, 4096, 8192, 16384];

export const METHOD_META: Record<
  FineTuneMethod,
  { label: string; short: string; bytesPerBaseParam: number; desc: string }
> = {
  qlora: {
    label: 'QLoRA (4-bit NF4)',
    short: 'QLoRA',
    bytesPerBaseParam: 0.55,
    desc: '4-bit NF4 base weights (0.55 B/param w/ double-quant) + BF16 LoRA adapters',
  },
  lora: {
    label: 'LoRA (BF16 Base)',
    short: 'LoRA',
    bytesPerBaseParam: 2.0,
    desc: 'Frozen BF16 base weights (2.0 B/param) + trainable BF16 LoRA adapters',
  },
  full: {
    label: 'Full Fine-Tune (BF16)',
    short: 'Full BF16',
    bytesPerBaseParam: 2.0,
    desc: 'All parameters trainable in BF16 — highest accuracy, highest VRAM demand',
  },
};

export const OPTIMIZER_META: Record<
  FineTuneOptimizer,
  { label: string; bytesPerTrainableParam: number; trlName: string; axolotlName: string; desc: string }
> = {
  adamw_8bit: {
    label: '8-bit Paged AdamW',
    bytesPerTrainableParam: 2,
    trlName: 'paged_adamw_8bit',
    axolotlName: 'paged_adamw_8bit',
    desc: 'bitsandbytes 8-bit states (2 bytes/trainable param)',
  },
  adamw_fp32: {
    label: 'AdamW (FP32)',
    bytesPerTrainableParam: 8,
    trlName: 'adamw_torch',
    axolotlName: 'adamw_torch',
    desc: 'Standard FP32 m & v momentum states (8 bytes/trainable param)',
  },
  sgd_lion: {
    label: 'SGD / Lion',
    bytesPerTrainableParam: 4,
    trlName: 'lion_32bit',
    axolotlName: 'lion_32bit',
    desc: 'Single momentum state (4 bytes/trainable param)',
  },
};

function safePositive(value: number, fallback: number): number {
  return Number.isFinite(value) && value > 0 ? value : fallback;
}

function safeNonNegative(value: number, fallback = 0): number {
  return Number.isFinite(value) && value >= 0 ? value : fallback;
}

/**
 * Estimates the exact number of trainable LoRA parameters based on transformer architecture.
 */
export function estimateLoraTrainableParams(
  model: ModelSpec,
  rank: LoraRank,
  targetModules: TargetModulesScope
): number {
  const safeRank = Math.max(1, Math.floor(safePositive(rank, 16)));
  const L = Math.max(1, Math.floor(safePositive(model.numHiddenLayers, 1)));
  const h = Math.max(256, safePositive(model.hiddenSize, 4096));
  const attnHeads = Math.max(1, safePositive(model.numAttentionHeads, 32));
  const kvHeads = Math.max(1, safePositive(model.numKeyValueHeads, attnHeads));
  const headDim =
    model.headDim && Number.isFinite(model.headDim) && model.headDim > 0
      ? model.headDim
      : Math.max(1, Math.round(h / attnHeads));
  const qDim = attnHeads * headDim;
  const kvDim = kvHeads * headDim;
  const inter = safePositive(model.intermediateSize, h * 4);

  if (targetModules === 'qv') {
    // q_proj: (h -> qDim), v_proj: (h -> kvDim)
    const perLayer = safeRank * (h + qDim) + safeRank * (h + kvDim);
    return L * perLayer;
  }

  // all-linear: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
  const attnPerLayer =
    safeRank * (h + qDim) + // q
    safeRank * (h + kvDim) + // k
    safeRank * (h + kvDim) + // v
    safeRank * (qDim + h); // o
  const mlpPerLayer =
    safeRank * (h + inter) + // gate
    safeRank * (h + inter) + // up
    safeRank * (inter + h); // down

  return L * (attnPerLayer + mlpPerLayer);
}

/**
 * Research-backed Fine-Tuning / LoRA / QLoRA VRAM breakdown calculator.
 */
export function calculateFineTuneVram(input: FineTuneInput): FineTuneBreakdown {
  const {
    model,
    usableVramGb,
    method,
    optimizer,
    loraRank,
    targetModules,
    microBatchSize,
    seqLength,
    gradientCheckpointing,
  } = input;

  const safeUsableVramGb = safeNonNegative(usableVramGb, 0);
  const safeMicroBatch = Math.max(1, Math.floor(safePositive(microBatchSize, 1)));
  const safeSeqLength = Math.max(128, Math.floor(safePositive(seqLength, 2048)));
  const safeParamsB = safePositive(model.totalParamsB, 0.1);
  const totalParams = safeParamsB * 1e9;
  const isAdapter = method === 'lora' || method === 'qlora';

  const trainableParams = isAdapter
    ? estimateLoraTrainableParams(model, loraRank, targetModules)
    : totalParams;

  const trainableParamsM = trainableParams / 1e6;
  const trainablePercent = (trainableParams / Math.max(1, totalParams)) * 100;

  // 1. Model Weights
  // QLoRA: 0.55 bytes/param (4-bit NF4 + double quant overhead) + BF16 adapters (2 B/trainable)
  // LoRA:  2.0 bytes/param (BF16 base) + BF16 adapters (2 B/trainable)
  // Full:  2.0 bytes/param (BF16 weights)
  const baseWeightBytes = totalParams * METHOD_META[method].bytesPerBaseParam;
  const adapterWeightBytes = isAdapter ? trainableParams * 2 : 0;
  const weightsGb = (baseWeightBytes + adapterWeightBytes) / BYTES_PER_GIB;

  // 2. Gradients (2 bytes per trainable param in BF16)
  const gradientsGb = (trainableParams * 2) / BYTES_PER_GIB;

  // 3. Optimizer States (AdamW FP32 = 8 B, 8-bit Paged AdamW = 2 B, SGD/Lion = 4 B per trainable param)
  const optBytesPerParam = OPTIMIZER_META[optimizer].bytesPerTrainableParam;
  const optimizerGb = (trainableParams * optBytesPerParam) / BYTES_PER_GIB;

  // 4. Activations (Transformer hidden + MLP + attention checkpoints with FlashAttention-2)
  // Based on Korthikanti et al. (Megatron-LM selective activation recomputation):
  // ~ (10 + 2 * inter/h) * B * S * H * L * 2 bytes (BF16) without checkpointing.
  // Gradient checkpointing reduces activation memory by ~80% (75-85% range).
  const L = Math.max(1, Math.floor(safePositive(model.numHiddenLayers, 1)));
  const H = Math.max(256, safePositive(model.hiddenSize, 4096));
  const safeInter = safePositive(model.intermediateSize, H * 4);
  const interRatio = Math.min(6, Math.max(2, safeInter / H));
  const perTokenLayerFactor = 10 + 2 * interRatio;
  const safeVocab = Math.max(1000, Math.min(safePositive(model.vocabSize, 32000), 152064));
  // Output logits buffer (B * S * V * 2 bytes) scaled for chunked cross-entropy
  const logitsBufferBytes = safeMicroBatch * safeSeqLength * safeVocab * 2 * 0.25;
  const rawActivationBytes =
    safeMicroBatch * safeSeqLength * L * H * perTokenLayerFactor * 2 + logitsBufferBytes;

  // Adapter methods only need to save input activations for target projections when checkpointed
  const methodActScale = method === 'full' ? 1.0 : 0.85;
  const activationsNoCkptGb = (rawActivationBytes * methodActScale) / BYTES_PER_GIB;
  const ckptReductionFactor = gradientCheckpointing ? 0.2 : 1.0; // 80% reduction
  const activationsGb = activationsNoCkptGb * ckptReductionFactor;
  // Always report the 80% savings from gradient checkpointing (actual when ON, potential when OFF)
  const activationSavingsGb = Math.max(0, activationsNoCkptGb * 0.8);

  // 5. CUDA / PyTorch runtime & allocator fragmentation overhead
  const cudaOverheadGb =
    0.85 + Math.min(2.2, weightsGb * 0.04 + (method === 'qlora' ? 0.35 : 0.15));

  const totalVramGb = weightsGb + gradientsGb + optimizerGb + activationsGb + cudaOverheadGb;
  const vramUsagePercent =
    safeUsableVramGb > 0 ? (totalVramGb / safeUsableVramGb) * 100 : 100;

  let verdict: FineTuneBreakdown['verdict'];
  let statusColor: 'green' | 'yellow' | 'red';
  let statusLabel: string;
  let statusDetail: string;

  if (safeUsableVramGb > 0 && totalVramGb <= safeUsableVramGb * 0.9) {
    verdict = 'FIT';
    statusColor = 'green';
    statusLabel = 'Fits Comfortably';
    statusDetail = `Training fits in VRAM with ${(safeUsableVramGb - totalVramGb).toFixed(
      1
    )} GB headroom for batching & PyTorch allocator spikes`;
  } else if (safeUsableVramGb > 0 && totalVramGb <= safeUsableVramGb) {
    verdict = 'TIGHT';
    statusColor = 'yellow';
    statusLabel = 'Tight VRAM Fit';
    statusDetail = `Only ${(safeUsableVramGb - totalVramGb).toFixed(
      1
    )} GB free — enable PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
  } else {
    verdict = 'NO_FIT';
    statusColor = 'red';
    statusLabel = safeUsableVramGb <= 0 ? 'GPU Required' : 'OOM — Exceeds VRAM';
    const deficit = Math.max(0, totalVramGb - safeUsableVramGb);
    statusDetail =
      safeUsableVramGb <= 0
        ? `Fine-tuning needs ~${totalVramGb.toFixed(1)} GB VRAM — select a GPU or rent a cloud GPU`
        : `Exceeds usable VRAM by ${deficit.toFixed(1)} GB — ${
            !gradientCheckpointing
              ? 'enable Gradient Checkpointing first'
              : method !== 'qlora'
              ? 'switch to QLoRA (4-bit NF4)'
              : 'reduce micro batch size or sequence length'
          }`;
  }

  const snippets = buildFineTuneSnippets({
    ...input,
    usableVramGb: safeUsableVramGb,
    microBatchSize: safeMicroBatch,
    seqLength: safeSeqLength,
  });

  return {
    weightsGb,
    gradientsGb,
    optimizerGb,
    activationsGb,
    activationsNoCkptGb,
    activationSavingsGb,
    cudaOverheadGb,
    totalVramGb,
    usableVramGb: safeUsableVramGb,
    vramUsagePercent,
    trainableParamsM,
    trainablePercent,
    verdict,
    statusColor,
    statusLabel,
    statusDetail,
    snippets,
  };
}

function buildFineTuneSnippets(input: FineTuneInput): FineTuneBreakdown['snippets'] {
  const {
    model,
    method,
    optimizer,
    loraRank,
    targetModules,
    microBatchSize,
    seqLength,
    gradientCheckpointing,
  } = input;

  const optInfo = OPTIMIZER_META[optimizer];
  const targetListPy =
    targetModules === 'qv'
      ? `["q_proj", "v_proj"]`
      : `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`;
  const targetListTrl = targetModules === 'qv' ? 'q_proj v_proj' : 'all-linear';

  const unsloth = `# Unsloth ${METHOD_META[method].short} Fine-Tuning (${model.name})
# pip install unsloth trl datasets
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="${model.repoId}",
    max_seq_length=${seqLength},
    load_in_4bit=${method === 'qlora' ? 'True' : 'False'},
    full_finetuning=${method === 'full' ? 'True' : 'False'},
)
${
  method !== 'full'
    ? `
model = FastLanguageModel.get_peft_model(
    model,
    r=${loraRank},
    lora_alpha=${loraRank * 2},
    target_modules=${targetListPy},
    use_gradient_checkpointing=${gradientCheckpointing ? '"unsloth"' : 'False'},
)`
    : ''
}

dataset = load_dataset("yahma/alpaca-cleaned", split="train[:2000]")
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        per_device_train_batch_size=${microBatchSize},
        gradient_accumulation_steps=${Math.max(1, Math.round(16 / microBatchSize))},
        max_seq_length=${seqLength},
        optim="${optInfo.trlName}",
        bf16=True,
        gradient_checkpointing=${gradientCheckpointing ? 'True' : 'False'},
        output_dir="./outputs/${model.id}-${method}",
    ),
)
trainer.train()`;

  const trl = `# Hugging Face TRL CLI (${METHOD_META[method].short})
# pip install trl peft bitsandbytes accelerate
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
trl sft \\
  --model_name_or_path ${model.repoId} \\
  --dataset_name yahma/alpaca-cleaned \\
  --max_seq_length ${seqLength} \\
  --per_device_train_batch_size ${microBatchSize} \\
  --gradient_accumulation_steps ${Math.max(1, Math.round(16 / microBatchSize))} \\
  --optim ${optInfo.trlName} \\
  --bf16 true \\${gradientCheckpointing ? '\n  --gradient_checkpointing true \\' : ''}${
    method !== 'full'
      ? `\n  --use_peft true \\\n  --lora_r ${loraRank} \\\n  --lora_alpha ${loraRank * 2} \\\n  --lora_target_modules ${targetListTrl} \\`
      : ''
  }${method === 'qlora' ? '\n  --load_in_4bit true \\\n  --bnb_4bit_quant_type nf4 \\\n  --bnb_4bit_use_double_quant true \\' : ''}
  --output_dir ./outputs/${model.id}-${method}`;

  const axolotl = `# axolotl_config.yml — run with: axolotl train axolotl_config.yml
base_model: ${model.repoId}
model_type: AutoModelForCausalLM
load_in_4bit: ${method === 'qlora' ? 'true' : 'false'}
bf16: auto
sequence_len: ${seqLength}
sample_packing: true
micro_batch_size: ${microBatchSize}
gradient_accumulation_steps: ${Math.max(1, Math.round(16 / microBatchSize))}
gradient_checkpointing: ${gradientCheckpointing ? 'true' : 'false'}
optimizer: ${optInfo.axolotlName}
learning_rate: ${method === 'full' ? '2e-5' : '2e-4'}
${
  method !== 'full'
    ? `adapter: ${method}
lora_r: ${loraRank}
lora_alpha: ${loraRank * 2}
lora_target_linear: ${targetModules === 'all-linear' ? 'true' : 'false'}${
        targetModules === 'qv' ? '\nlora_target_modules:\n  - q_proj\n  - v_proj' : ''
      }`
    : '# Full parameter fine-tuning (no adapter)'
}
datasets:
  - path: yahma/alpaca-cleaned
    type: alpaca
output_dir: ./outputs/${model.id}-${method}`;

  return { unsloth, trl, axolotl };
}
