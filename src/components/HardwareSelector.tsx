import React, { useMemo, useState } from 'react';
import { Cpu, Sliders, Search, MemoryStick, Gauge, Check, HelpCircle } from 'lucide-react';
import { HARDWARE_CATEGORIES, HARDWARE_DATABASE } from '../data/hardware';
import { HardwareProfile } from '../types';

interface HardwareSelectorProps {
  selectedHardware: HardwareProfile;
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
}

export const HardwareSelector: React.FC<HardwareSelectorProps> = ({
  selectedHardware,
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
}) => {
  const [search, setSearch] = useState('');
  const [activeCategory, setActiveCategory] = useState<(typeof HARDWARE_CATEGORIES)[number]>('All');

  const filteredHardware = useMemo(() => {
    const q = search.trim().toLowerCase();
    return HARDWARE_DATABASE.filter((hw) => {
      const catOk = activeCategory === 'All' || hw.category === activeCategory;
      const searchOk =
        !q ||
        hw.name.toLowerCase().includes(q) ||
        hw.vendor.toLowerCase().includes(q) ||
        (hw.arch?.toLowerCase().includes(q) ?? false);
      return catOk && searchOk;
    });
  }, [search, activeCategory]);

  const effectiveVram = isCustomMode
    ? customVramGb
    : selectedHardware.vramGb * (selectedHardware.unifiedMemory ? 1 : gpuCount);

  return (
    <section className="glass-card rounded-3xl p-5 sm:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-amber-400/25 bg-amber-500/20">
            <Cpu className="h-4 w-4 text-amber-200" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-white">2. Your GPU &amp; System Hardware</h2>
            <p className="text-xs text-slate-400">
              Choose from {HARDWARE_DATABASE.length} GPUs &amp; Apple Silicon chips or dial custom specs
            </p>
          </div>
        </div>

        <div className="flex rounded-xl border border-white/15 bg-black/30 p-0.5 text-xs">
          <button
            type="button"
            onClick={() => onToggleCustomMode(false)}
            className={`rounded-lg px-3 py-1 font-medium transition ${
              !isCustomMode
                ? 'bg-white/15 text-white shadow'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Presets ({HARDWARE_DATABASE.length})
          </button>
          <button
            type="button"
            onClick={() => onToggleCustomMode(true)}
            className={`flex items-center gap-1 rounded-lg px-3 py-1 font-medium transition ${
              isCustomMode
                ? 'bg-amber-500/25 text-amber-200 shadow'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Sliders className="h-3 w-3" />
            <span>Custom</span>
          </button>
        </div>
      </div>

      {/* Beginner-friendly GPU finder helper tip */}
      <div className="mb-3.5 flex items-start gap-2 rounded-2xl border border-violet-400/20 bg-violet-500/[0.07] px-3 py-2 text-[11px] text-slate-300">
        <HelpCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" />
        <span>
          <strong className="text-white">Don&apos;t know your GPU?</strong>{' '}
          <span className="text-slate-200">Windows:</span> Press{' '}
          <kbd className="rounded bg-black/50 px-1 py-0.5 font-mono text-[10px] text-amber-200">
            Ctrl+Shift+Esc
          </kbd>{' '}
          → Performance → GPU · <span className="text-slate-200">Mac:</span>  → About This Mac ·{' '}
          <span className="text-slate-200">No GPU?</span> Use <strong>Custom → 0 GB</strong>.
        </span>
      </div>

      {!isCustomMode ? (
        <>
          {/* Search + Category Pills */}
          <div className="relative mb-3">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search RTX 5090, 4070 Laptop, RX 7900 XTX, M4 Max..."
              className="w-full rounded-2xl border border-white/15 bg-black/30 py-2 pl-10 pr-4 text-sm text-white placeholder-slate-500 outline-none transition focus:border-amber-400/50"
            />
          </div>

          <div className="mb-3 flex flex-wrap gap-1.5">
            {HARDWARE_CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setActiveCategory(cat)}
                className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                  activeCategory === cat
                    ? 'border border-amber-400/50 bg-amber-500/20 text-amber-100'
                    : 'border border-white/10 bg-white/[0.04] text-slate-400 hover:border-white/20 hover:text-white'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          {/* Scrollable GPU List */}
          <div className="mb-4 max-h-60 space-y-1.5 overflow-y-auto pr-1">
            {filteredHardware.map((hw) => {
              const active = selectedHardware.id === hw.id;
              return (
                <button
                  key={hw.id}
                  type="button"
                  onClick={() => onSelectHardware(hw)}
                  className={`flex w-full items-center justify-between rounded-2xl border px-3.5 py-2.5 text-left transition ${
                    active
                      ? 'border-amber-400/55 bg-amber-500/15 shadow-md shadow-amber-950/40'
                      : 'border-white/10 bg-white/[0.03] hover:border-white/20 hover:bg-white/[0.06]'
                  }`}
                >
                  <div className="min-w-0 pr-2">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-xs font-semibold text-white">{hw.name}</span>
                      {active && <Check className="h-3.5 w-3.5 shrink-0 text-amber-300" />}
                    </div>
                    <div className="mt-0.5 flex items-center gap-2 text-[10px] text-slate-400">
                      <span>{hw.arch ?? hw.vendor}</span>
                      <span>•</span>
                      <span>{hw.bandwidthGbS} GB/s</span>
                      {hw.unifiedMemory && (
                        <>
                          <span>•</span>
                          <span className="text-violet-300">Unified Memory</span>
                        </>
                      )}
                    </div>
                  </div>
                  <div className="shrink-0 text-right">
                    <span className="rounded-lg bg-white/10 px-2 py-1 font-mono text-xs font-bold text-white">
                      {hw.vramGb} GB
                    </span>
                  </div>
                </button>
              );
            })}
            {filteredHardware.length === 0 && (
              <div className="rounded-2xl border border-white/10 bg-white/[0.02] p-4 text-center text-xs text-slate-400">
                No matching GPU found. Switch to <strong>Custom</strong> mode to enter exact VRAM.
              </div>
            )}
          </div>
        </>
      ) : (
        /* Custom Hardware Sliders */
        <div className="mb-4 space-y-4 rounded-2xl border border-amber-400/25 bg-amber-500/[0.06] p-4">
          <div>
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-medium text-slate-200">
                <MemoryStick className="h-3.5 w-3.5 text-amber-300" />
                Custom GPU VRAM
              </span>
              <span className="font-mono font-bold text-amber-200">
                {customVramGb === 0 ? '0 GB (CPU-only)' : `${customVramGb} GB`}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={192}
              step={2}
              value={customVramGb}
              onChange={(e) => onChangeCustomVramGb(Number(e.target.value))}
              className="glass-slider w-full"
            />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
              <span>0 GB (CPU)</span>
              <span>24 GB</span>
              <span>64 GB</span>
              <span>128 GB</span>
              <span>192 GB</span>
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-medium text-slate-200">
                <Gauge className="h-3.5 w-3.5 text-violet-300" />
                Memory Bandwidth
              </span>
              <span className="font-mono font-bold text-violet-200">{customBandwidthGbS} GB/s</span>
            </div>
            <input
              type="range"
              min={100}
              max={3400}
              step={20}
              value={customBandwidthGbS}
              onChange={(e) => onChangeCustomBandwidthGbS(Number(e.target.value))}
              className="glass-slider w-full"
            />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
              <span>100 GB/s (M3)</span>
              <span>500 GB/s (4070)</span>
              <span>1008 GB/s (4090)</span>
              <span>3350 GB/s (H100)</span>
            </div>
          </div>
        </div>
      )}

      {/* Multi-GPU & System RAM Controls */}
      <div className="glass-subcard space-y-3.5 rounded-2xl p-3.5">
        {!isCustomMode && !selectedHardware.unifiedMemory && (
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-300">GPU Count (Multi-GPU)</span>
            <div className="flex gap-1.5">
              {[1, 2, 4].map((cnt) => (
                <button
                  key={cnt}
                  type="button"
                  onClick={() => onChangeGpuCount(cnt)}
                  className={`rounded-lg px-2.5 py-1 font-mono text-xs font-semibold transition ${
                    gpuCount === cnt
                      ? 'border border-violet-400/50 bg-violet-500/25 text-white'
                      : 'border border-white/10 bg-white/[0.04] text-slate-400 hover:text-white'
                  }`}
                >
                  {cnt}×
                </button>
              ))}
            </div>
          </div>
        )}

        <div>
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              {selectedHardware.unifiedMemory && !isCustomMode
                ? 'Unified Memory Pool (Shared CPU + GPU)'
                : 'System RAM (for CPU Layer Offloading)'}
            </span>
            <span className="font-mono font-semibold text-white">
              {selectedHardware.unifiedMemory && !isCustomMode
                ? `${selectedHardware.vramGb} GB (~${Math.round(
                    selectedHardware.vramGb * (selectedHardware.usableRatio ?? 0.75)
                  )} GB GPU)`
                : `${systemRamGb} GB`}
            </span>
          </div>
          {(!selectedHardware.unifiedMemory || isCustomMode) && (
            <>
              <input
                type="range"
                min={8}
                max={256}
                step={8}
                value={systemRamGb}
                onChange={(e) => onChangeSystemRamGb(Number(e.target.value))}
                className="glass-slider w-full"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                <span>8 GB</span>
                <span>32 GB</span>
                <span>64 GB</span>
                <span>128 GB</span>
                <span>256 GB</span>
              </div>
            </>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-white/10 pt-2.5 text-xs">
          <span className="text-slate-400">Active Hardware Pool</span>
          <span className="font-mono font-semibold text-amber-200">
            {effectiveVram} GB VRAM •{' '}
            {isCustomMode
              ? customBandwidthGbS
              : Math.round(
                  selectedHardware.bandwidthGbS *
                    (selectedHardware.unifiedMemory ? 1 : gpuCount)
                )}{' '}
            GB/s
          </span>
        </div>
      </div>
    </section>
  );
};
