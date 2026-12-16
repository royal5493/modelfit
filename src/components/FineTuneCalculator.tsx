import React, { useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Flame,
  Layers,
  ShieldCheck,
  Sliders,
  Sparkles,
  Terminal,
} from 'lucide-react';
import { HARDWARE_DATABASE } from '../data/hardware';
import { PRESET_MODELS } from '../data/models';
import {
  FINETUNE_SEQ_LENGTHS,
  LORA_RANKS,
  METHOD_META,
  OPTIMIZER_META,
  calculateFineTuneVram,
} from '../lib/finetune';
import { copyToClipboard } from '../lib/clipboard';
import {
  FineTuneMethod,
  FineTuneOptimizer,
  HardwareProfile,
  LoraRank,
  ModelSpec,
  TargetModulesScope,
} from '../types';

interface FineTuneCalculatorProps {
  selectedModel: ModelSpec;
  onSelectModel: (m: ModelSpec) => void;
  effectiveHardware: HardwareProfile;
  gpuCount: number;
  onSelectHardware: (hw: HardwareProfile) => void;
}

export const FineTuneCalculator: React.FC<FineTuneCalculatorProps> = ({
  selectedModel,
  onSelectModel,
  effectiveHardware,
  gpuCount,
  onSelectHardware,
}) => {
  const [method, setMethod] = useState<FineTuneMethod>('qlora');
  const [optimizer, setOptimizer] = useState<FineTuneOptimizer>('adamw_8bit');
  const [loraRank, setLoraRank] = useState<LoraRank>(16);
  const [targetModules, setTargetModules] = useState<TargetModulesScope>('all-linear');
  const [microBatchSize, setMicroBatchSize] = useState<number>(2);
  const [seqLength, setSeqLength] = useState<number>(2048);
  const [gradientCheckpointing, setGradientCheckpointing] = useState<boolean>(true);
  const [snippetTab, setSnippetTab] = useState<'unsloth' | 'trl' | 'axolotl'>('unsloth');
  const [copied, setCopied] = useState<boolean>(false);

  const effectiveCount = effectiveHardware.unifiedMemory ? 1 : Math.max(1, gpuCount);
  const usableRatio = effectiveHardware.unifiedMemory
    ? effectiveHardware.usableRatio ?? 0.75
    : 0.96;
  const usableVramGb = effectiveHardware.vramGb * effectiveCount * usableRatio;

  const breakdown = useMemo(
    () =>
      calculateFineTuneVram({
        model: selectedModel,
        usableVramGb,
        method,
        optimizer,
        loraRank,
        targetModules,
        microBatchSize,
        seqLength,
        gradientCheckpointing,
      }),
    [
      selectedModel,
      usableVramGb,
      method,
      optimizer,
      loraRank,
      targetModules,
      microBatchSize,
      seqLength,
      gradientCheckpointing,
    ]
  );

  const denom = Math.max(breakdown.usableVramGb, breakdown.totalVramGb, 1);
  const weightsPct = (breakdown.weightsGb / denom) * 100;
  const gradsPct = (breakdown.gradientsGb / denom) * 100;
  const optPct = (breakdown.optimizerGb / denom) * 100;
  const actPct = (breakdown.activationsGb / denom) * 100;
  const cudaPct = (breakdown.cudaOverheadGb / denom) * 100;
  const limitPct = (breakdown.usableVramGb / denom) * 100;

  const verdictBadgeClass =
    breakdown.statusColor === 'green'
      ? 'border-emerald-400/40 bg-emerald-500/20 text-emerald-200 glow-green'
      : breakdown.statusColor === 'yellow'
      ? 'border-amber-400/40 bg-amber-500/20 text-amber-200 glow-yellow'
      : 'border-rose-400/40 bg-rose-500/20 text-rose-200 glow-red';

  const activeSnippet = breakdown.snippets[snippetTab];

  const handleCopy = async () => {
    await copyToClipboard(activeSnippet);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="glass-card rounded-3xl p-5 sm:p-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-[11px] font-medium text-violet-200">
              <Flame className="h-3.5 w-3.5 text-amber-300" />
              <span>Fine-Tuning, LoRA &amp; QLoRA VRAM Calculator</span>
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white sm:text-2xl">
              {METHOD_META[method].label}{' '}
              <span className="font-normal text-slate-400">for</span>{' '}
              <span className="bg-gradient-to-r from-violet-300 to-amber-200 bg-clip-text text-transparent">
                {selectedModel.name}
              </span>
            </h2>
            <p className="text-xs text-slate-300 sm:text-sm">{breakdown.statusDetail}</p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="glass-subcard rounded-2xl px-4 py-2 text-right">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Trainable Params
              </div>
              <div className="font-mono text-sm font-bold text-white">
                {breakdown.trainableParamsM >= 1000
                  ? `${(breakdown.trainableParamsM / 1000).toFixed(2)}B`
                  : `${breakdown.trainableParamsM.toFixed(1)}M`}{' '}
                <span className="text-xs font-normal text-violet-300">
                  ({breakdown.trainablePercent.toFixed(2)}%)
                </span>
              </div>
            </div>
            <span
              className={`rounded-2xl border px-4 py-2.5 text-xs font-bold tracking-wide ${verdictBadgeClass}`}
            >
              {breakdown.statusLabel}
            </span>
          </div>
        </div>
      </div>

      {/* Controls Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Left: Model, Hardware, Method & Optimizer */}
        <section className="glass-card space-y-5 rounded-3xl p-5 sm:p-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-400/30 bg-violet-500/20">
              <Cpu className="h-4 w-4 text-violet-200" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">1. Base Model, GPU &amp; Method</h3>
              <p className="text-xs text-slate-400">
                Select target LLM, training GPU, precision method &amp; optimizer
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300">Base Model</label>
              <select
                value={selectedModel.id}
                onChange={(e) => {
                  const found = PRESET_MODELS.find((m) => m.id === e.target.value);
                  if (found) onSelectModel(found);
                }}
                className="w-full rounded-2xl border border-white/15 bg-black/50 px-3 py-2 text-xs text-white outline-none focus:border-violet-400/60"
              >
                {!PRESET_MODELS.some((m) => m.id === selectedModel.id) && (
                  <option value={selectedModel.id} className="bg-[#0d0a1a] text-white">
                    {selectedModel.name} ({selectedModel.totalParamsB}B · Live HF)
                  </option>
                )}
                {PRESET_MODELS.map((m) => (
                  <option key={m.id} value={m.id} className="bg-[#0d0a1a] text-white">
                    {m.name} ({m.totalParamsB}B)
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300">Training GPU</label>
              <select
                value={effectiveHardware.id}
                onChange={(e) => {
                  const found = HARDWARE_DATABASE.find((h) => h.id === e.target.value);
                  if (found) onSelectHardware(found);
                }}
                className="w-full rounded-2xl border border-white/15 bg-black/50 px-3 py-2 text-xs text-white outline-none focus:border-violet-400/60"
              >
                {HARDWARE_DATABASE.map((hw) => (
                  <option key={hw.id} value={hw.id} className="bg-[#0d0a1a] text-white">
                    {hw.name} ({hw.vramGb} GB)
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Method */}
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">Fine-Tuning Method</label>
            <div className="grid grid-cols-3 gap-2">
              {(['qlora', 'lora', 'full'] as FineTuneMethod[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setMethod(m)}
                  className={`rounded-2xl border p-2.5 text-left transition ${
                    method === m
                      ? 'border-violet-400/60 bg-violet-500/25 text-white shadow-md shadow-violet-950/40'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                  }`}
                >
                  <div className="text-xs font-bold">{METHOD_META[m].short}</div>
                  <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                    {METHOD_META[m].bytesPerBaseParam} B/param
                  </div>
                </button>
              ))}
            </div>
            <p className="text-[11px] text-slate-400">{METHOD_META[method].desc}</p>
          </div>

          {/* Optimizer */}
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">Optimizer</label>
            <div className="grid grid-cols-3 gap-2">
              {(['adamw_8bit', 'adamw_fp32', 'sgd_lion'] as FineTuneOptimizer[]).map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setOptimizer(opt)}
                  className={`rounded-2xl border p-2.5 text-left transition ${
                    optimizer === opt
                      ? 'border-amber-400/60 bg-amber-500/20 text-white'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                  }`}
                >
                  <div className="text-xs font-bold">{OPTIMIZER_META[opt].label}</div>
                  <div className="mt-0.5 font-mono text-[10px] text-amber-200/80">
                    {OPTIMIZER_META[opt].bytesPerTrainableParam} B/trainable
                  </div>
                </button>
              ))}
            </div>
            <p className="text-[11px] text-slate-400">{OPTIMIZER_META[optimizer].desc}</p>
          </div>
        </section>

        {/* Right: LoRA Hyperparameters, Batch, Sequence, Gradient Checkpointing */}
        <section className="glass-card space-y-5 rounded-3xl p-5 sm:p-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-400/30 bg-amber-500/20">
              <Sliders className="h-4 w-4 text-amber-200" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">2. Adapter &amp; Training Controls</h3>
              <p className="text-xs text-slate-400">
                Tune LoRA rank, target projections, batch size &amp; checkpointing
              </p>
            </div>
          </div>

          {/* LoRA Rank & Target Modules */}
          <div className={`space-y-4 ${method === 'full' ? 'opacity-45 pointer-events-none' : ''}`}>
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">LoRA Rank (r)</span>
                <span className="font-mono text-violet-300">
                  r = {loraRank} (alpha = {loraRank * 2})
                </span>
              </div>
              <div className="grid grid-cols-5 gap-1.5">
                {LORA_RANKS.map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setLoraRank(r)}
                    className={`rounded-xl border py-1.5 font-mono text-xs font-bold transition ${
                      loraRank === r
                        ? 'border-violet-400/60 bg-violet-500/30 text-white'
                        : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                    }`}
                  >
                    r={r}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="text-xs font-medium text-slate-300">Target Modules</span>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setTargetModules('qv')}
                  className={`rounded-xl border px-3 py-2 text-left text-xs transition ${
                    targetModules === 'qv'
                      ? 'border-violet-400/60 bg-violet-500/25 text-white'
                      : 'border-white/10 bg-white/[0.04] text-slate-300'
                  }`}
                >
                  <div className="font-semibold">q_proj, v_proj</div>
                  <div className="text-[10px] text-slate-400">Minimal adapter footprint</div>
                </button>
                <button
                  type="button"
                  onClick={() => setTargetModules('all-linear')}
                  className={`rounded-xl border px-3 py-2 text-left text-xs transition ${
                    targetModules === 'all-linear'
                      ? 'border-violet-400/60 bg-violet-500/25 text-white'
                      : 'border-white/10 bg-white/[0.04] text-slate-300'
                  }`}
                >
                  <div className="font-semibold">all-linear (Recommended)</div>
                  <div className="text-[10px] text-slate-400">q/k/v/o + gate/up/down</div>
                </button>
              </div>
            </div>
          </div>

          {/* Micro Batch Size */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Micro Batch Size (per GPU)</span>
              <span className="font-mono font-bold text-amber-200">{microBatchSize}</span>
            </div>
            <input
              type="range"
              min={1}
              max={16}
              step={1}
              value={microBatchSize}
              onChange={(e) => setMicroBatchSize(Number(e.target.value))}
              className="glass-slider w-full"
            />
            <div className="flex justify-between font-mono text-[10px] text-slate-500">
              <span>1</span>
              <span>4</span>
              <span>8</span>
              <span>12</span>
              <span>16</span>
            </div>
          </div>

          {/* Sequence Length */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Sequence Length (Tokens)</span>
              <span className="font-mono font-bold text-white">{seqLength.toLocaleString()}</span>
            </div>
            <div className="grid grid-cols-6 gap-1.5">
              {FINETUNE_SEQ_LENGTHS.map((len) => (
                <button
                  key={len}
                  type="button"
                  onClick={() => setSeqLength(len)}
                  className={`rounded-xl border py-1.5 font-mono text-[11px] font-semibold transition ${
                    seqLength === len
                      ? 'border-amber-400/60 bg-amber-500/25 text-amber-100'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                  }`}
                >
                  {len >= 1024 ? `${len / 1024}K` : len}
                </button>
              ))}
            </div>
          </div>

          {/* Gradient Checkpointing Toggle */}
          <button
            type="button"
            onClick={() => setGradientCheckpointing((v) => !v)}
            className={`flex w-full items-center justify-between rounded-2xl border p-3.5 text-left transition ${
              gradientCheckpointing
                ? 'border-emerald-400/45 bg-emerald-500/15 text-white'
                : 'border-white/15 bg-white/[0.04] text-slate-300'
            }`}
          >
            <div className="flex items-center gap-2.5">
              <ShieldCheck
                className={`h-4 w-4 ${
                  gradientCheckpointing ? 'text-emerald-300' : 'text-slate-400'
                }`}
              />
              <div>
                <div className="text-xs font-bold">Gradient Checkpointing</div>
                <div className="text-[11px] text-slate-300">
                  {gradientCheckpointing
                    ? `Active — saves ~80% activation memory (-${breakdown.activationSavingsGb.toFixed(
                        2
                      )} GB)`
                    : `Off — enabling saves ${breakdown.activationSavingsGb.toFixed(2)} GB VRAM`}
                </div>
              </div>
            </div>
            <span
              className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-bold ${
                gradientCheckpointing
                  ? 'bg-emerald-400/25 text-emerald-200'
                  : 'bg-white/10 text-slate-400'
              }`}
            >
              {gradientCheckpointing ? 'ON' : 'OFF'}
            </span>
          </button>
        </section>
      </div>

      {/* Liquid Glass Stacked VRAM Breakdown Bar */}
      <section className="glass-card space-y-4 rounded-3xl p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-violet-300" />
            <h3 className="text-sm font-bold text-white">
              Training VRAM Breakdown (Weights + Gradients + Optimizer + Activations + CUDA)
            </h3>
          </div>
          <span className="font-mono text-sm font-bold text-white">
            {breakdown.totalVramGb.toFixed(2)} GB{' '}
            <span className="text-xs font-normal text-slate-400">
              / {breakdown.usableVramGb.toFixed(1)} GB usable ({breakdown.vramUsagePercent.toFixed(0)}%)
            </span>
          </span>
        </div>

        {/* Stacked Bar */}
        <div className="relative h-5 w-full overflow-hidden rounded-full border border-white/15 bg-black/50">
          <div className="flex h-full w-full">
            <div
              style={{ width: `${weightsPct}%` }}
              className="h-full bg-gradient-to-r from-violet-500 to-indigo-500 transition-all duration-300"
              title={`Weights: ${breakdown.weightsGb.toFixed(2)} GB`}
            />
            <div
              style={{ width: `${gradsPct}%` }}
              className="h-full bg-gradient-to-r from-fuchsia-500 to-pink-500 transition-all duration-300"
              title={`Gradients: ${breakdown.gradientsGb.toFixed(2)} GB`}
            />
            <div
              style={{ width: `${optPct}%` }}
              className="h-full bg-gradient-to-r from-amber-400 to-orange-500 transition-all duration-300"
              title={`Optimizer: ${breakdown.optimizerGb.toFixed(2)} GB`}
            />
            <div
              style={{ width: `${actPct}%` }}
              className="h-full bg-gradient-to-r from-emerald-400 to-teal-500 transition-all duration-300"
              title={`Activations: ${breakdown.activationsGb.toFixed(2)} GB`}
            />
            <div
              style={{ width: `${cudaPct}%` }}
              className="h-full bg-sky-400/85 transition-all duration-300"
              title={`CUDA Overhead: ${breakdown.cudaOverheadGb.toFixed(2)} GB`}
            />
          </div>
          {breakdown.totalVramGb > breakdown.usableVramGb && (
            <div
              style={{ left: `${limitPct}%` }}
              className="absolute bottom-0 top-0 w-0.5 bg-white shadow-[0_0_10px_#fff]"
              title={`Usable VRAM Limit (${breakdown.usableVramGb.toFixed(1)} GB)`}
            />
          )}
        </div>

        {/* Component Cards */}
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
          <div className="glass-subcard rounded-2xl p-3">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
              <span className="h-2.5 w-2.5 rounded-full bg-violet-400" />
              <span>Weights</span>
            </div>
            <div className="mt-1 font-mono text-base font-bold text-white">
              {breakdown.weightsGb.toFixed(2)} GB
            </div>
          </div>

          <div className="glass-subcard rounded-2xl p-3">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
              <span className="h-2.5 w-2.5 rounded-full bg-fuchsia-400" />
              <span>Gradients</span>
            </div>
            <div className="mt-1 font-mono text-base font-bold text-white">
              {breakdown.gradientsGb.toFixed(2)} GB
            </div>
          </div>

          <div className="glass-subcard rounded-2xl p-3">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
              <span>Optimizer</span>
            </div>
            <div className="mt-1 font-mono text-base font-bold text-white">
              {breakdown.optimizerGb.toFixed(2)} GB
            </div>
          </div>

          <div className="glass-subcard rounded-2xl p-3">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              <span>Activations</span>
            </div>
            <div className="mt-1 font-mono text-base font-bold text-white">
              {breakdown.activationsGb.toFixed(2)} GB
            </div>
          </div>

          <div className="glass-subcard rounded-2xl p-3">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
              <span className="h-2.5 w-2.5 rounded-full bg-sky-400" />
              <span>CUDA Overhead</span>
            </div>
            <div className="mt-1 font-mono text-base font-bold text-white">
              {breakdown.cudaOverheadGb.toFixed(2)} GB
            </div>
          </div>
        </div>
      </section>

      {/* Ready-to-Run Fine-Tuning Snippets */}
      <section className="glass-card rounded-3xl p-5 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-400/30 bg-violet-500/20">
              <Terminal className="h-4 w-4 text-violet-200" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">Ready-to-Run Training Recipe</h3>
              <p className="text-xs text-slate-400">
                Auto-configured for Unsloth, Hugging Face TRL, and Axolotl
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 rounded-xl border border-white/10 bg-black/40 p-1">
            {(
              [
                { id: 'unsloth', label: 'Unsloth' },
                { id: 'trl', label: 'TRL CLI' },
                { id: 'axolotl', label: 'Axolotl YAML' },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => {
                  setSnippetTab(t.id);
                  setCopied(false);
                }}
                className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                  snippetTab === t.id
                    ? 'bg-violet-500/40 text-white'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div className="relative">
          <pre className="overflow-x-auto rounded-2xl border border-white/15 bg-black/60 p-4 pr-24 font-mono text-xs leading-relaxed text-violet-100">
            {activeSnippet}
          </pre>
          <button
            type="button"
            onClick={handleCopy}
            className="glass-pill absolute right-3 top-3 flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium text-white"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-300" />
                <span className="text-emerald-300">Copied!</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                <span>Copy</span>
              </>
            )}
          </button>
        </div>

        <div className="mt-3 flex items-center gap-1.5 text-[11px] text-slate-400">
          <Sparkles className="h-3.5 w-3.5 text-amber-300" />
          <span>
            Tip: Unsloth reduces QLoRA activation memory by an additional 30–60% via custom Triton
            kernels.
          </span>
        </div>
      </section>
    </div>
  );
};
