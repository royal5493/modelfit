import React from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Zap,
  Sparkles,
  SlidersHorizontal,
} from 'lucide-react';
import {
  ContextLength,
  KvCacheDtype,
  ModelSpec,
  QuantCalculation,
  QuantId,
} from '../types';
import { CONTEXT_OPTIONS } from '../lib/calculator';
import { VramBreakdownBar } from './VramBreakdownBar';

interface FitMatrixProps {
  model: ModelSpec;
  results: QuantCalculation[];
  selectedQuantId: QuantId;
  onSelectQuantId: (id: QuantId) => void;
  contextLength: ContextLength;
  onChangeContextLength: (ctx: ContextLength) => void;
  kvDtype: KvCacheDtype;
  onChangeKvDtype: (dtype: KvCacheDtype) => void;
}

export const FitMatrix: React.FC<FitMatrixProps> = ({
  model,
  results,
  selectedQuantId,
  onSelectQuantId,
  contextLength,
  onChangeContextLength,
  kvDtype,
  onChangeKvDtype,
}) => {
  const activeCalc = results.find((r) => r.quant.id === selectedQuantId) ?? results[0];

  const getBadgeClasses = (color: 'green' | 'yellow' | 'red') => {
    if (color === 'green') {
      return 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200 glow-green';
    }
    if (color === 'yellow') {
      return 'border-amber-400/40 bg-amber-500/15 text-amber-200 glow-yellow';
    }
    return 'border-rose-400/40 bg-rose-500/15 text-rose-200 glow-red';
  };

  const getIcon = (color: 'green' | 'yellow' | 'red') => {
    if (color === 'green') return <CheckCircle2 className="h-4 w-4 text-emerald-400" />;
    if (color === 'yellow') return <AlertTriangle className="h-4 w-4 text-amber-400" />;
    return <XCircle className="h-4 w-4 text-rose-400" />;
  };

  return (
    <section className="glass-card rounded-3xl p-5 sm:p-6">
      {/* Top Controls */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-emerald-400/25 bg-emerald-500/20">
            <Sparkles className="h-4 w-4 text-emerald-200" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-white">
              3. Quantization &amp; VRAM Compatibility Matrix
            </h2>
            <p className="text-xs text-slate-400">
              Click any quantization row to inspect memory breakdown &amp; generate tailored run commands
            </p>
          </div>
        </div>

        {/* Context Length & KV Cache Dtype */}
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1 rounded-2xl border border-white/15 bg-black/35 p-1">
            <span className="px-2 text-[11px] font-medium text-slate-400">Context:</span>
            {CONTEXT_OPTIONS.map((opt) => {
              const exceedsModel = opt.value > model.maxPositionEmbeddings;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => onChangeContextLength(opt.value)}
                  className={`rounded-xl px-2.5 py-1 font-mono text-xs font-semibold transition ${
                    contextLength === opt.value
                      ? 'bg-gradient-to-r from-violet-500/70 to-amber-500/60 text-white shadow'
                      : 'text-slate-400 hover:text-white'
                  } ${exceedsModel ? 'opacity-60' : ''}`}
                  title={
                    exceedsModel
                      ? `Exceeds model native max context (${Math.round(
                          model.maxPositionEmbeddings / 1024
                        )}K)`
                      : `${opt.value.toLocaleString()} tokens`
                  }
                >
                  {opt.label}
                </button>
              );
            })}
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
        </div>
      </div>

      {/* Selected Quantization Hero Breakdown */}
      <div className="glass-subcard mb-5 rounded-2xl p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${getBadgeClasses(
                activeCalc.statusColor
              )}`}
            >
              {getIcon(activeCalc.statusColor)}
              {activeCalc.statusLabel}
            </span>
            <div>
              <span className="font-mono text-sm font-bold text-white">
                {activeCalc.quant.label}
              </span>
              <span className="ml-2 text-xs text-slate-400">{activeCalc.statusDetail}</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {activeCalc.verdict !== 'NO_FIT' && (
              <div className="rounded-xl border border-violet-400/25 bg-violet-500/10 px-3 py-1.5 font-mono text-xs text-violet-200">
                {activeCalc.gpuLayers}/{activeCalc.totalLayers} layers on GPU
              </div>
            )}
            <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-black/30 px-3 py-1.5">
              <Zap className="h-4 w-4 text-amber-300" />
              <span className="font-mono text-sm font-bold text-white">
                {activeCalc.estTokensPerSec > 0
                  ? `~${activeCalc.estTokensPerSec.toFixed(1)} tok/s`
                  : 'N/A'}
              </span>
              <span className="text-[11px] text-slate-400">est. speed</span>
            </div>
          </div>
        </div>

        <VramBreakdownBar calc={activeCalc} />
      </div>

      {/* Glowing Compatibility Matrix Table */}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[680px] border-separate border-spacing-y-2 text-left text-xs">
          <thead>
            <tr className="text-[11px] uppercase tracking-wider text-slate-400">
              <th className="px-3 pb-1">Quantization</th>
              <th className="px-3 pb-1">Weights</th>
              <th className="px-3 pb-1">KV Cache ({kvDtype})</th>
              <th className="px-3 pb-1">Total VRAM</th>
              <th className="px-3 pb-1">Est. Speed</th>
              <th className="px-3 pb-1 text-right">Compatibility Verdict</th>
            </tr>
          </thead>
          <tbody>
            {results.map((r) => {
              const isSelected = r.quant.id === selectedQuantId;
              return (
                <tr
                  key={r.quant.id}
                  onClick={() => onSelectQuantId(r.quant.id)}
                  className={`cursor-pointer transition ${
                    isSelected
                      ? 'bg-white/[0.11] shadow-lg'
                      : 'bg-white/[0.035] hover:bg-white/[0.07]'
                  }`}
                >
                  <td className="rounded-l-2xl border-y border-l border-white/10 px-3 py-3">
                    <div className="flex items-center gap-2">
                      <span
                        className={`h-2.5 w-2.5 rounded-full ${
                          r.statusColor === 'green'
                            ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                            : r.statusColor === 'yellow'
                            ? 'bg-amber-400 shadow-[0_0_8px_#fbbf24]'
                            : 'bg-rose-500 shadow-[0_0_8px_#f43f5e]'
                        }`}
                      />
                      <div>
                        <div className="font-mono font-bold text-white">{r.quant.id}</div>
                        <div className="text-[10px] text-slate-400">{r.quant.qualityNote}</div>
                      </div>
                    </div>
                  </td>

                  <td className="border-y border-white/10 px-3 py-3 font-mono text-slate-200">
                    {r.weightsGb.toFixed(2)} GB
                  </td>

                  <td className="border-y border-white/10 px-3 py-3 font-mono text-amber-200">
                    {r.kvCacheGb.toFixed(2)} GB
                  </td>

                  <td className="border-y border-white/10 px-3 py-3">
                    <div className="font-mono font-bold text-white">
                      {r.totalVramGb.toFixed(2)} GB
                    </div>
                    <div className="text-[10px] text-slate-400">
                      {r.usableVramGb > 0
                        ? `${Math.round(r.vramUsagePercent)}% of usable VRAM`
                        : 'CPU-only (0 GB VRAM)'}
                    </div>
                  </td>

                  <td className="border-y border-white/10 px-3 py-3 font-mono">
                    {r.estTokensPerSec > 0 ? (
                      <div>
                        <span className="font-semibold text-violet-200">
                          ~{r.estTokensPerSec.toFixed(1)} tok/s
                        </span>
                        <div className="text-[10px] text-slate-400">
                          {r.gpuLayers}/{r.totalLayers} layers on GPU
                        </div>
                      </div>
                    ) : (
                      <span className="text-slate-500">—</span>
                    )}
                  </td>

                  <td className="rounded-r-2xl border-y border-r border-white/10 px-3 py-3 text-right">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold ${getBadgeClasses(
                        r.statusColor
                      )}`}
                    >
                      {getIcon(r.statusColor)}
                      {r.statusLabel}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
};
