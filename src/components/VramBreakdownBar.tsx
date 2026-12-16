import React from 'react';
import { QuantCalculation } from '../types';

interface VramBreakdownBarProps {
  calc: QuantCalculation;
}

export const VramBreakdownBar: React.FC<VramBreakdownBarProps> = ({ calc }) => {
  const denom = Math.max(calc.usableVramGb, calc.totalVramGb, 0.01);
  const weightPct = (calc.weightsGb / denom) * 100;
  const kvPct = (calc.kvCacheGb / denom) * 100;
  const overheadPct = (calc.overheadGb / denom) * 100;
  const vramLimitPct = (calc.usableVramGb / denom) * 100;

  return (
    <div className="space-y-2">
      <div className="relative h-3.5 w-full overflow-hidden rounded-full border border-white/15 bg-black/45">
        <div className="flex h-full w-full">
          <div
            style={{ width: `${weightPct}%` }}
            className="h-full bg-gradient-to-r from-violet-500 to-fuchsia-500 transition-all duration-300"
            title={`Weights: ${calc.weightsGb.toFixed(2)} GB`}
          />
          <div
            style={{ width: `${kvPct}%` }}
            className="h-full bg-gradient-to-r from-amber-400 to-orange-500 transition-all duration-300"
            title={`KV Cache: ${calc.kvCacheGb.toFixed(2)} GB`}
          />
          <div
            style={{ width: `${overheadPct}%` }}
            className="h-full bg-sky-400/80 transition-all duration-300"
            title={`Runtime Overhead: ${calc.overheadGb.toFixed(2)} GB`}
          />
        </div>
        {calc.totalVramGb > calc.usableVramGb && (
          <div
            style={{ left: `${vramLimitPct}%` }}
            className="absolute bottom-0 top-0 w-0.5 bg-white shadow-[0_0_8px_#fff]"
            title={`Usable VRAM Limit (${calc.usableVramGb.toFixed(1)} GB)`}
          />
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-300">
        <div className="flex flex-wrap items-center gap-3">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-violet-400" />
            Weights: <strong className="font-mono text-white">{calc.weightsGb.toFixed(2)} GB</strong>
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            KV Cache: <strong className="font-mono text-white">{calc.kvCacheGb.toFixed(2)} GB</strong>
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            Overhead: <strong className="font-mono text-white">{calc.overheadGb.toFixed(2)} GB</strong>
          </span>
        </div>
        <span className="font-mono text-slate-300">
          Total <strong className="text-white">{calc.totalVramGb.toFixed(2)} GB</strong> /{' '}
          {calc.usableVramGb.toFixed(1)} GB usable VRAM
        </span>
      </div>
    </div>
  );
};
