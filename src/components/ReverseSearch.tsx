import React, { useMemo, useState } from 'react';
import {
  Sparkles,
  Zap,
  Layers,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  SlidersHorizontal,
  Filter,
  Cpu,
  HardDrive,
} from 'lucide-react';
import {
  ContextLength,
  HardwareProfile,
  KvCacheDtype,
  ModelCategory,
  ModelSpec,
  QuantId,
} from '../types';
import { MODEL_CATEGORIES, PRESET_MODELS } from '../data/models';
import { CONTEXT_OPTIONS, rankModelsForHardware } from '../lib/calculator';
import { HardwareSelector } from './HardwareSelector';

type SortOption = 'recommended' | 'speed' | 'size';

interface ReverseSearchProps {
  selectedHardware: HardwareProfile;
  effectiveHardware: HardwareProfile;
  onSelectHardware: (hw: HardwareProfile) => void;
  gpuCount: number;
  onChangeGpuCount: (count: number) => void;
  systemRamGb: number;
  onChangeSystemRamGb: (ram: number) => void;
  isCustomMode: boolean;
  onToggleCustomMode: (custom: boolean) => void;
  customVramGb: number;
  onChangeCustomVramGb: (vram: number) => void;
  customBandwidthGbS: number;
  onChangeCustomBandwidthGbS: (bw: number) => void;
  contextLength: ContextLength;
  onChangeContextLength: (ctx: ContextLength) => void;
  kvDtype: KvCacheDtype;
  onChangeKvDtype: (dtype: KvCacheDtype) => void;
  onInspectModel: (model: ModelSpec, quantId: QuantId) => void;
}

export const ReverseSearch: React.FC<ReverseSearchProps> = ({
  selectedHardware,
  effectiveHardware,
  onSelectHardware,
  gpuCount,
  onChangeGpuCount,
  systemRamGb,
  onChangeSystemRamGb,
  isCustomMode,
  onToggleCustomMode,
  customVramGb,
  onChangeCustomVramGb,
  customBandwidthGbS,
  onChangeCustomBandwidthGbS,
  contextLength,
  onChangeContextLength,
  kvDtype,
  onChangeKvDtype,
  onInspectModel,
}) => {
  const [activeCategory, setActiveCategory] = useState<'All' | ModelCategory>('All');
  const [includeHybrid, setIncludeHybrid] = useState<boolean>(true);
  const [sortBy, setSortBy] = useState<SortOption>('recommended');
  const [showHardwarePicker, setShowHardwarePicker] = useState<boolean>(true);

  const rankedAll = useMemo(
    () =>
      rankModelsForHardware(PRESET_MODELS, {
        hardware: effectiveHardware,
        gpuCount: isCustomMode ? 1 : gpuCount,
        systemRamGb,
        contextLength,
        kvDtype,
      }),
    [effectiveHardware, isCustomMode, gpuCount, systemRamGb, contextLength, kvDtype]
  );

  const filteredRanked = useMemo(() => {
    const list = rankedAll.filter((item) => {
      if (item.fitTier === 'NO_FIT') return false;
      if (!includeHybrid && item.fitTier === 'HYBRID') return false;
      if (activeCategory !== 'All') {
        return item.model.categories?.includes(activeCategory) ?? false;
      }
      return true;
    });

    if (sortBy === 'speed') {
      return [...list].sort(
        (a, b) => b.bestQuant.estTokensPerSec - a.bestQuant.estTokensPerSec
      );
    }
    if (sortBy === 'size') {
      return [...list].sort((a, b) => b.model.totalParamsB - a.model.totalParamsB);
    }
    return list;
  }, [rankedAll, includeHybrid, activeCategory, sortBy]);

  const fullGpuCount = useMemo(
    () =>
      rankedAll.filter(
        (r) =>
          r.fitTier === 'FULL_GPU' &&
          (activeCategory === 'All' || r.model.categories?.includes(activeCategory))
      ).length,
    [rankedAll, activeCategory]
  );

  const hybridCount = useMemo(
    () =>
      rankedAll.filter(
        (r) =>
          r.fitTier === 'HYBRID' &&
          (activeCategory === 'All' || r.model.categories?.includes(activeCategory))
      ).length,
    [rankedAll, activeCategory]
  );

  const topPick = filteredRanked[0];

  const hwTitle =
    !isCustomMode && gpuCount > 1 && !effectiveHardware.unifiedMemory
      ? `${gpuCount}× ${effectiveHardware.name}`
      : effectiveHardware.name;

  return (
    <div className="space-y-6">
      {/* Reverse Search Hero Banner */}
      <div className="glass-card overflow-hidden rounded-3xl p-5 sm:p-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-violet-400/30 bg-violet-500/15 px-3 py-1 text-[11px] font-medium text-violet-200">
              <Sparkles className="h-3.5 w-3.5 text-amber-300" />
              <span>Reverse Search • Best Models for My PC</span>
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white sm:text-2xl">
              Top Local LLMs for{' '}
              <span className="bg-gradient-to-r from-violet-300 to-amber-200 bg-clip-text text-transparent">
                {hwTitle}
              </span>
            </h2>
            <p className="text-xs text-slate-300 sm:text-sm">
              Ranked across <strong className="text-white">{PRESET_MODELS.length} verified models</strong>{' '}
              by quantization quality, VRAM fit, layer split, and DDR5/VRAM bandwidth speed.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2.5 sm:gap-3">
            <div className="glass-subcard rounded-2xl px-3.5 py-2.5 text-center">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Full GPU</div>
              <div className="mt-0.5 font-mono text-base font-bold text-emerald-300">
                {fullGpuCount}
              </div>
            </div>
            <div className="glass-subcard rounded-2xl px-3.5 py-2.5 text-center">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Hybrid RAM</div>
              <div className="mt-0.5 font-mono text-base font-bold text-amber-300">
                {hybridCount}
              </div>
            </div>
            <div className="glass-subcard rounded-2xl px-3.5 py-2.5 text-center">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Top Speed</div>
              <div className="mt-0.5 font-mono text-base font-bold text-violet-200">
                {topPick ? `${topPick.bestQuant.estTokensPerSec.toFixed(0)} t/s` : '—'}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Collapsible Hardware Picker */}
      <div className="space-y-3">
        <div className="flex items-center justify-between px-1">
          <div className="flex items-center gap-2 text-xs text-slate-300">
            <Cpu className="h-4 w-4 text-amber-300" />
            <span>
              Active Rig: <strong className="text-white">{hwTitle}</strong> ·{' '}
              <span className="font-mono text-violet-200">
                {effectiveHardware.vramGb * (isCustomMode || effectiveHardware.unifiedMemory ? 1 : gpuCount)} GB VRAM
              </span>
              {!effectiveHardware.unifiedMemory && (
                <>
                  {' '}
                  + <span className="font-mono text-amber-200">{systemRamGb} GB RAM</span>
                </>
              )}
            </span>
          </div>
          <button
            type="button"
            onClick={() => setShowHardwarePicker((prev) => !prev)}
            className="glass-pill rounded-xl px-3 py-1.5 text-xs font-medium text-slate-200"
          >
            {showHardwarePicker ? 'Hide Hardware Picker' : 'Change GPU / RAM'}
          </button>
        </div>

        {showHardwarePicker && (
          <HardwareSelector
            selectedHardware={selectedHardware}
            onSelectHardware={onSelectHardware}
            gpuCount={gpuCount}
            onChangeGpuCount={onChangeGpuCount}
            systemRamGb={systemRamGb}
            onChangeSystemRamGb={onChangeSystemRamGb}
            isCustomMode={isCustomMode}
            onToggleCustomMode={onToggleCustomMode}
            customVramGb={customVramGb}
            onChangeCustomVramGb={onChangeCustomVramGb}
            customBandwidthGbS={customBandwidthGbS}
            onChangeCustomBandwidthGbS={onChangeCustomBandwidthGbS}
          />
        )}
      </div>

      {/* Filter & Context Toolbar */}
      <section className="glass-card rounded-3xl p-4 sm:p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          {/* Category Pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 flex items-center gap-1 text-xs font-medium text-slate-400">
              <Filter className="h-3.5 w-3.5 text-violet-300" />
              Category:
            </span>
            {MODEL_CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setActiveCategory(cat)}
                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                  activeCategory === cat
                    ? 'border border-violet-400/60 bg-gradient-to-r from-violet-500/35 to-amber-500/25 text-white shadow'
                    : 'border border-white/10 bg-white/[0.04] text-slate-400 hover:border-white/25 hover:text-white'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          {/* Context, KV, Hybrid & Sort Controls */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex items-center gap-1 rounded-2xl border border-white/15 bg-black/35 p-1">
              <span className="px-2 text-[11px] font-medium text-slate-400">Context:</span>
              {CONTEXT_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => onChangeContextLength(opt.value)}
                  className={`rounded-xl px-2.5 py-1 font-mono text-xs font-semibold transition ${
                    contextLength === opt.value
                      ? 'bg-gradient-to-r from-violet-500/70 to-amber-500/60 text-white shadow'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1 rounded-2xl border border-white/15 bg-black/35 p-1">
              <SlidersHorizontal className="ml-1.5 h-3 w-3 text-slate-400" />
              <span className="px-1 text-[11px] font-medium text-slate-400">KV:</span>
              {(['FP16', 'Q8_0'] as KvCacheDtype[]).map((dtype) => (
                <button
                  key={dtype}
                  type="button"
                  onClick={() => onChangeKvDtype(dtype)}
                  className={`rounded-xl px-2 py-1 font-mono text-[11px] font-semibold transition ${
                    kvDtype === dtype
                      ? 'bg-white/15 text-white'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {dtype}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setIncludeHybrid((v) => !v)}
              className={`rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                includeHybrid
                  ? 'border-amber-400/45 bg-amber-500/15 text-amber-200'
                  : 'border-white/10 bg-white/[0.04] text-slate-400 hover:text-white'
              }`}
            >
              {includeHybrid ? 'Hybrid Offload: On' : 'Full GPU Only'}
            </button>

            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortOption)}
              aria-label="Sort compatible models"
              className="rounded-xl border border-white/15 bg-black/50 px-3 py-1.5 text-xs font-medium text-slate-200 outline-none focus:border-violet-400/60"
            >
              <option value="recommended">Sort: Best Overall</option>
              <option value="speed">Sort: Fastest tok/s</option>
              <option value="size">Sort: Largest Model</option>
            </select>
          </div>
        </div>
      </section>

      {/* Ranked Compatible Models Grid */}
      {filteredRanked.length === 0 ? (
        <div className="glass-card rounded-3xl p-10 text-center">
          <p className="text-sm font-medium text-slate-200">
            No models match this filter for the current VRAM/RAM budget.
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Try enabling <strong>Hybrid Offload</strong>, lowering context to 4K, or switching category to <strong>All</strong>.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {filteredRanked.map((item, idx) => {
            const { model, bestQuant, fitTier } = item;
            const isFullGpu = fitTier === 'FULL_GPU';
            const isMoe = Boolean(model.numLocalExperts && model.numLocalExperts > 1);
            const denom = Math.max(bestQuant.usableVramGb, bestQuant.totalVramGb, 0.1);
            const weightPct = (bestQuant.weightsGb / denom) * 100;
            const kvPct = (bestQuant.kvCacheGb / denom) * 100;
            const overheadPct = (bestQuant.overheadGb / denom) * 100;
            const vramMarkerPct = Math.min(100, (bestQuant.usableVramGb / denom) * 100);

            return (
              <article
                key={model.id}
                className="glass-card flex flex-col justify-between rounded-3xl p-5 transition hover:border-white/25"
              >
                <div>
                  {/* Card Header */}
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="rounded-lg border border-white/15 bg-white/10 px-1.5 py-0.5 font-mono text-[10px] font-bold text-amber-200">
                          #{idx + 1}
                        </span>
                        <h3 className="truncate text-sm font-bold text-white">{model.name}</h3>
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400">
                        <span>{model.provider}</span>
                        <span>•</span>
                        <span className="font-mono text-slate-200">
                          {model.totalParamsB}B
                          {isMoe && (
                            <span className="text-amber-300"> ({model.activeParamsB}B active)</span>
                          )}
                        </span>
                      </div>
                    </div>

                    {/* Full GPU vs Hybrid Badge */}
                    <span
                      className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1 text-[10px] font-semibold ${
                        isFullGpu
                          ? bestQuant.verdict === 'FIT'
                            ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200 glow-green'
                            : 'border-amber-400/40 bg-amber-500/15 text-amber-200 glow-yellow'
                          : 'border-amber-400/40 bg-amber-500/15 text-amber-200 glow-yellow'
                      }`}
                    >
                      {isFullGpu && bestQuant.verdict === 'FIT' ? (
                        <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                      ) : (
                        <AlertTriangle className="h-3 w-3 text-amber-400" />
                      )}
                      <span>{isFullGpu ? 'Full GPU' : 'Hybrid Offload'}</span>
                    </span>
                  </div>

                  {/* Category Tags */}
                  <div className="mt-2.5 flex flex-wrap gap-1">
                    {model.categories?.map((cat) => (
                      <span
                        key={cat}
                        className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          cat === 'MoE'
                            ? 'bg-amber-500/20 text-amber-200'
                            : cat === 'Coding'
                            ? 'bg-sky-500/20 text-sky-200'
                            : cat === 'Reasoning'
                            ? 'bg-violet-500/20 text-violet-200'
                            : cat === 'Vision'
                            ? 'bg-fuchsia-500/20 text-fuchsia-200'
                            : 'bg-white/10 text-slate-300'
                        }`}
                      >
                        {cat}
                      </span>
                    ))}
                  </div>

                  {/* Key Metrics Row */}
                  <div className="glass-subcard mt-3.5 grid grid-cols-2 gap-2 rounded-2xl p-3">
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-slate-400">
                        Best Quant
                      </div>
                      <div className="mt-0.5 flex items-baseline gap-1.5">
                        <span className="font-mono text-sm font-bold text-white">
                          {bestQuant.quant.id}
                        </span>
                        <span className="text-[10px] text-slate-400">
                          {bestQuant.quant.bitsPerWeight} bpw
                        </span>
                      </div>
                    </div>

                    <div className="text-right">
                      <div className="text-[10px] uppercase tracking-wider text-slate-400">
                        Est. Speed
                      </div>
                      <div className="mt-0.5 flex items-center justify-end gap-1 font-mono text-sm font-bold text-amber-200">
                        <Zap className="h-3.5 w-3.5 text-amber-300" />
                        <span>~{bestQuant.estTokensPerSec.toFixed(1)} tok/s</span>
                      </div>
                    </div>
                  </div>

                  {/* Layer Split Line */}
                  <div className="mt-2.5 flex items-center justify-between text-[11px] text-slate-300">
                    <span className="flex items-center gap-1.5 font-mono">
                      <Layers className="h-3.5 w-3.5 text-violet-300" />
                      {bestQuant.layerSplitLabel}
                    </span>
                  </div>

                  {/* Compact VRAM Usage Bar */}
                  <div className="mt-2.5 space-y-1.5">
                    <div className="relative h-2.5 w-full overflow-hidden rounded-full border border-white/15 bg-black/45">
                      <div className="flex h-full w-full">
                        <div
                          style={{ width: `${weightPct}%` }}
                          className="h-full bg-gradient-to-r from-violet-500 to-fuchsia-500"
                        />
                        <div
                          style={{ width: `${kvPct}%` }}
                          className="h-full bg-gradient-to-r from-amber-400 to-orange-500"
                        />
                        <div
                          style={{ width: `${overheadPct}%` }}
                          className="h-full bg-sky-400/80"
                        />
                      </div>
                      {bestQuant.totalVramGb > bestQuant.usableVramGb && (
                        <div
                          style={{ left: `${vramMarkerPct}%` }}
                          className="absolute bottom-0 top-0 w-0.5 bg-white shadow-[0_0_6px_#fff]"
                          title={`Usable VRAM limit (${bestQuant.usableVramGb.toFixed(1)} GB)`}
                        />
                      )}
                    </div>

                    <div className="flex items-center justify-between font-mono text-[10px] text-slate-400">
                      <span>
                        <strong className="text-slate-200">
                          {bestQuant.totalVramGb.toFixed(1)} GB
                        </strong>{' '}
                        / {bestQuant.usableVramGb.toFixed(1)} GB VRAM
                      </span>
                      {bestQuant.ramOffloadGb > 0 ? (
                        <span className="flex items-center gap-1 text-amber-300">
                          <HardDrive className="h-3 w-3" />+{bestQuant.ramOffloadGb.toFixed(1)} GB RAM
                        </span>
                      ) : (
                        <span className="text-emerald-300">
                          {Math.round(bestQuant.vramUsagePercent)}% used
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {/* 1-Click Inspect / Run Command Action */}
                <button
                  type="button"
                  onClick={() => onInspectModel(model, bestQuant.quant.id)}
                  className="mt-4 flex w-full items-center justify-center gap-2 rounded-2xl border border-violet-300/30 bg-gradient-to-r from-violet-600/70 via-fuchsia-600/60 to-amber-500/65 px-4 py-2.5 text-xs font-semibold text-white shadow-lg shadow-violet-950/40 transition hover:brightness-110"
                >
                  <span>Inspect / Get Run Command</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
};
