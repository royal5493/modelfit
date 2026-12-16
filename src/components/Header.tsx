import React from 'react';
import {
  Activity,
  Compass,
  Cpu,
  Flame,
  Github,
  Server,
  Sliders,
  Sparkles,
  Terminal,
} from 'lucide-react';
import { AppMode } from '../types';

interface HeaderProps {
  mode: AppMode;
  onChangeMode: (mode: AppMode) => void;
  onOpenCliModal: () => void;
  gpuCountInDb: number;
  presetModelCount: number;
}

const NAV_ITEMS: { id: AppMode; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'checker', label: 'Model Checker', icon: Sliders },
  { id: 'reverse', label: 'Best for My PC', icon: Compass },
  { id: 'finetune', label: 'Fine-Tune (LoRA)', icon: Flame },
  { id: 'cluster', label: 'Multi-GPU', icon: Server },
  { id: 'benchmarks', label: 'Benchmarks', icon: Activity },
];

export const Header: React.FC<HeaderProps> = ({
  mode,
  onChangeMode,
  onOpenCliModal,
  gpuCountInDb,
  presetModelCount,
}) => {
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-[#07060d]/75 backdrop-blur-2xl">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <div className="relative flex h-10 w-10 items-center justify-center rounded-2xl border border-white/20 bg-gradient-to-br from-violet-500/35 via-fuchsia-500/20 to-amber-500/30 shadow-lg shadow-violet-900/30">
            <Cpu className="h-5 w-5 text-violet-200" />
            <span className="absolute -right-0.5 -top-0.5 h-2.5 w-2.5 rounded-full bg-emerald-400 ring-2 ring-[#07060d]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-white sm:text-xl">
                Model
                <span className="bg-gradient-to-r from-violet-300 via-fuchsia-200 to-amber-300 bg-clip-text text-transparent">
                  Fit
                </span>
              </h1>
              <span className="hidden rounded-full border border-violet-400/30 bg-violet-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-violet-200 sm:inline-block">
                v0.3.0
              </span>
            </div>
            <p className="hidden text-xs text-slate-400 sm:block">
              Will It Run on My PC? • Local AI, Fine-Tuning &amp; Cluster Planner
            </p>
          </div>
        </div>

        {/* 5-Tab Mode Switcher */}
        <nav
          aria-label="App Mode"
          className="order-3 w-full overflow-x-auto pb-0.5 xl:order-2 xl:w-auto xl:pb-0"
        >
          <div className="inline-flex min-w-full items-center gap-1 rounded-2xl border border-white/15 bg-white/[0.05] p-1 backdrop-blur-xl xl:min-w-0">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = mode === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onChangeMode(id)}
                  className={`flex flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-xl px-3 py-1.5 text-xs font-semibold transition xl:flex-initial ${
                    active
                      ? 'bg-gradient-to-r from-violet-500/80 via-fuchsia-500/65 to-amber-500/70 text-white shadow-md shadow-violet-950/50'
                      : 'text-slate-300 hover:bg-white/[0.05] hover:text-white'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
        </nav>

        <div className="order-2 flex items-center gap-2 xl:order-3">
          <div className="hidden items-center gap-2.5 rounded-full border border-white/10 bg-white/[0.04] px-3 py-1.5 text-[11px] text-slate-300 2xl:flex">
            <span className="flex items-center gap-1">
              <Sparkles className="h-3 w-3 text-amber-300" />
              <strong className="text-white">{gpuCountInDb}</strong> GPUs
            </span>
            <span className="h-3 w-px bg-white/15" />
            <span>
              <strong className="text-white">{presetModelCount}</strong> Models
            </span>
          </div>

          <button
            type="button"
            onClick={onOpenCliModal}
            className="glass-pill flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium text-amber-200 hover:text-amber-100"
          >
            <Terminal className="h-3.5 w-3.5" />
            <span>CLI</span>
          </button>

          <a
            href="https://huggingface.co/models"
            target="_blank"
            rel="noreferrer"
            className="glass-pill hidden items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium text-slate-200 md:flex"
            title="Browse Hugging Face Models"
          >
            <Github className="h-3.5 w-3.5" />
            <span>HF Hub</span>
          </a>
        </div>
      </div>
    </header>
  );
};
