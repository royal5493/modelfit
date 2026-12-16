import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';

import {
  buildRunCommands,
  calculateClusterFit,
  calculateFitMatrix,
  calculateKvCacheGb,
  getRecommendedQuant,
  rankModelsForHardware,
} from '../src/lib/calculator.ts';
import { calculateFineTuneVram } from '../src/lib/finetune.ts';
import { parseHuggingFaceRepoId } from '../src/lib/huggingface.ts';
import { HARDWARE_DATABASE } from '../src/data/hardware.ts';
import { PRESET_MODELS } from '../src/data/models.ts';

const rtx4090 = HARDWARE_DATABASE.find((h) => h.id === 'rtx-4090')!;
const h100 = HARDWARE_DATABASE.find((h) => h.id === 'h100-80')!;
const qwen7b = PRESET_MODELS.find((m) => m.id === 'qwen2.5-7b')!;
const deepseekR1 = PRESET_MODELS.find((m) => m.id === 'deepseek-r1-671b')!;
const qwen3Moe = PRESET_MODELS.find((m) => m.id === 'qwen3-30b-a3b')!;

test('CPU-only laptop (0 GB VRAM) runs Qwen 7B Q4_K_M in CPU/RAM mode without NaN', () => {
  const cpuLaptop = {
    id: 'cpu-only',
    name: 'CPU Only (0GB)',
    vendor: 'Custom' as const,
    category: 'Custom' as const,
    vramGb: 0,
    bandwidthGbS: 60,
    unifiedMemory: false,
  };

  const results = calculateFitMatrix({
    model: qwen7b,
    hardware: cpuLaptop,
    gpuCount: 1,
    systemRamGb: 16,
    contextLength: 4096,
    kvDtype: 'FP16',
  });

  const q4 = results.find((r) => r.quant.id === 'Q4_K_M')!;
  assert.equal(q4.verdict, 'OFFLOAD');
  assert.equal(q4.gpuLayers, 0);
  assert.equal(q4.statusLabel, 'CPU / RAM Only');
  assert.ok(Number.isFinite(q4.estTokensPerSec) && q4.estTokensPerSec > 0);
  assert.ok(Number.isFinite(q4.vramUsagePercent));

  const cmds = buildRunCommands(qwen7b, q4, 4096, 1);
  assert.ok(cmds.llamaCpp.includes('--n-gpu-layers 0'));
  assert.ok(cmds.ollama.includes('ollama run'));
});

test('128K context scales KV cache accurately and halves with Q8_0 KV dtype', () => {
  const kv4k = calculateKvCacheGb(qwen7b, 4096, 'FP16');
  const kv128k = calculateKvCacheGb(qwen7b, 131072, 'FP16');
  const kv128kQ8 = calculateKvCacheGb(qwen7b, 131072, 'Q8_0');

  assert.ok(Math.abs(kv128k / kv4k - 32) < 0.01);
  assert.ok(Math.abs(kv128k / kv128kQ8 - 2) < 0.01);
});

test('MoE models (DeepSeek-R1 671B MLA & Qwen3-30B-A3B) compute active-param speeds accurately', () => {
  const dsCluster = calculateClusterFit({
    mode: 'discrete',
    hardware: h100,
    nodeCount: 8,
    interconnect: 'nvlink',
    model: deepseekR1,
    quantId: 'Q4_K_M',
    contextLength: 32768,
    kvDtype: 'FP16',
  });
  assert.equal(dsCluster.verdict, 'FIT');
  assert.ok(dsCluster.kvCacheGb < 5, `Expected MLA KV cache < 5 GB, got ${dsCluster.kvCacheGb}`);
  assert.ok(dsCluster.estTokensPerSec > 50);
  assert.ok(dsCluster.commands.vllm.includes('--tensor-parallel-size 8'));

  const q3Matrix = calculateFitMatrix({
    model: qwen3Moe,
    hardware: rtx4090,
    gpuCount: 1,
    systemRamGb: 64,
    contextLength: 16384,
    kvDtype: 'FP16',
  });
  const q3Best = getRecommendedQuant(q3Matrix);
  assert.equal(q3Best.verdict, 'FIT');
  assert.ok(q3Best.estTokensPerSec > 140);
});

test('Negative, zero, and NaN inputs never produce NaN or Infinity in calculator.ts', () => {
  const badHw = {
    id: 'bad',
    name: 'Bad',
    vendor: 'Custom' as const,
    category: 'Custom' as const,
    vramGb: -10,
    bandwidthGbS: Number.NaN,
    unifiedMemory: false,
  };
  const badModel = {
    ...qwen7b,
    totalParamsB: Number.NaN,
    activeParamsB: -2,
    numHiddenLayers: 0,
    numAttentionHeads: 0,
    numKeyValueHeads: 0,
    headDim: 0,
    maxPositionEmbeddings: 0,
  };

  const results = calculateFitMatrix({
    model: badModel,
    hardware: badHw,
    gpuCount: 0,
    systemRamGb: -8,
    contextLength: 4096,
    kvDtype: 'FP16',
  });

  for (const r of results) {
    assert.ok(Number.isFinite(r.totalVramGb));
    assert.ok(Number.isFinite(r.estTokensPerSec));
    assert.ok(Number.isFinite(r.vramUsagePercent));
  }

  const ranked = rankModelsForHardware([badModel], {
    hardware: badHw,
    gpuCount: 0,
    systemRamGb: 0,
    contextLength: 4096,
    kvDtype: 'FP16',
  });
  assert.equal(ranked.length, 1);
  assert.ok(Number.isFinite(ranked[0].score));
});

test('FineTuneCalculator guards microBatchSize=0/NaN, 0 VRAM, and reports potential checkpoint savings', () => {
  const offCkpt = calculateFineTuneVram({
    model: qwen7b,
    usableVramGb: 23,
    method: 'qlora',
    optimizer: 'adamw_8bit',
    loraRank: 16,
    targetModules: 'all-linear',
    microBatchSize: 2,
    seqLength: 2048,
    gradientCheckpointing: false,
  });
  // Potential savings must be > 0 even when checkpointing is OFF
  assert.ok(offCkpt.activationSavingsGb > 0.5);

  const badInput = calculateFineTuneVram({
    model: qwen7b,
    usableVramGb: 0,
    method: 'qlora',
    optimizer: 'adamw_8bit',
    loraRank: 16,
    targetModules: 'qv',
    microBatchSize: 0,
    seqLength: -100,
    gradientCheckpointing: true,
  });
  assert.equal(badInput.verdict, 'NO_FIT');
  assert.equal(badInput.statusLabel, 'GPU Required');
  assert.ok(!badInput.snippets.unsloth.includes('Infinity'));
  assert.ok(!badInput.snippets.trl.includes('Infinity'));
  assert.ok(!badInput.snippets.axolotl.includes('Infinity'));
  assert.ok(badInput.snippets.trl.includes('--use_peft true'));
  assert.ok(badInput.snippets.trl.includes('--load_in_4bit true'));
});

test('parseHuggingFaceRepoId accepts model pages and rejects datasets, spaces, docs, settings', () => {
  assert.equal(
    parseHuggingFaceRepoId('https://huggingface.co/Qwen/Qwen2.5-7B-Instruct'),
    'Qwen/Qwen2.5-7B-Instruct'
  );
  assert.equal(parseHuggingFaceRepoId('deepseek-ai/DeepSeek-R1'), 'deepseek-ai/DeepSeek-R1');
  assert.equal(parseHuggingFaceRepoId('https://huggingface.co/datasets/yahma/alpaca-cleaned'), null);
  assert.equal(parseHuggingFaceRepoId('https://huggingface.co/spaces/gradio/demo'), null);
  assert.equal(parseHuggingFaceRepoId('https://huggingface.co/docs/transformers/index'), null);
  assert.equal(parseHuggingFaceRepoId('https://huggingface.co/settings/tokens'), null);
  assert.equal(parseHuggingFaceRepoId('https://huggingface.co/models'), null);
});

test('Chrome extension content.js URL filter only injects on actual HF model pages', () => {
  const contentJsPath = path.resolve(process.cwd(), 'extension', 'content.js');
  const code = fs.readFileSync(contentJsPath, 'utf8');

  // Extract IGNORED_PREFIXES, RESERVED_SECOND_SEGMENTS, VALID_MODEL_SUBROUTES, and extractRepoId
  const fnMatch = code.match(
    /const IGNORED_PREFIXES = new Set\([\s\S]*?function extractRepoId\(pathname\) \{[\s\S]*?\n  \}/
  );
  assert.ok(fnMatch, 'Could not locate extractRepoId in extension/content.js');

  const sandbox: Record<string, unknown> = { DEFAULT_PROFILE: {} };
  vm.runInNewContext(`${fnMatch[0]}\nthis.extractRepoId = extractRepoId;`, sandbox);
  const extractRepoId = sandbox.extractRepoId as (p: string) => string | null;

  // Should match valid model pages
  assert.equal(extractRepoId('/Qwen/Qwen2.5-7B-Instruct'), 'Qwen/Qwen2.5-7B-Instruct');
  assert.equal(extractRepoId('/Qwen/Qwen2.5-7B-Instruct/tree/main'), 'Qwen/Qwen2.5-7B-Instruct');
  assert.equal(extractRepoId('/deepseek-ai/DeepSeek-R1/discussions/1'), 'deepseek-ai/DeepSeek-R1');

  // Should reject non-model pages
  assert.equal(extractRepoId('/models'), null);
  assert.equal(extractRepoId('/models?sort=trending'), null);
  assert.equal(extractRepoId('/datasets/yahma/alpaca-cleaned'), null);
  assert.equal(extractRepoId('/spaces/gradio/demo'), null);
  assert.equal(extractRepoId('/docs/transformers/main'), null);
  assert.equal(extractRepoId('/settings/profile'), null);
  assert.equal(extractRepoId('/Qwen/collections'), null);
  assert.equal(extractRepoId('/Qwen/likes'), null);
  assert.equal(extractRepoId('/Qwen/spaces'), null);
});
