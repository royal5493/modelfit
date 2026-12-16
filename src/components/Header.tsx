import React from 'react';
import { Cpu, Sparkles, Terminal, Github, Compass, Sliders } from 'lucide-react';
import { AppMode } from '../types';

interface HeaderProps {
  mode: AppMode;
  onChangeMode: (mode: AppMode) => void;
  onOpenCliModal: () => void;
  gpuCountInDb: number;
  presetModelCount: number;
}

export const Header: React.FC<HeaderProps> = ({
  mode,
  onChangeMode,
  onOpenCliModal,
  gpuCountInDb,
  presetModelCount,
}) => {
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-[#07060d]/70 backdrop-blur-2xl">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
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
                v0.2.0
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Will It Run on My PC? • Live Hugging Face + Local AI Calculator
            </p>
          </div>
        </div>

        {/* Mode Switcher */}
        <nav
          aria-label="App Mode"
          className="order-3 flex w-full items-center justify-center sm:order-2 sm:w-auto"
        >
          <div className="flex w-full rounded-2xl border border-white/15 bg-white/[0.05] p-1 backdrop-blur-xl sm:w-auto">
            <button
              type="button"
              onClick={() => onChangeMode('checker')}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold transition sm:flex-initial ${
                mode === 'checker'
                  ? 'bg-gradient-to-r from-violet-500/75 to-fuchsia-500/65 text-white shadow-md shadow-violet-950/50'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <Sliders className="h-3.5 w-3.5" />
              <span>Model Checker</span>
            </button>
            <button
              type="button"
              onClick={() => onChangeMode('reverse')}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold transition sm:flex-initial ${
                mode === 'reverse'
                  ? 'bg-gradient-to-r from-violet-500/75 via-fuchsia-500/65 to-amber-500/70 text-white shadow-md shadow-amber-950/50'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <Compass className="h-3.5 w-3.5" />
              <span>Best Models for My PC</span>
            </button>
          </div>
        </nav>

        <div className="order-2 flex items-center gap-2.5 sm:order-3">
          <div className="hidden items-center gap-3 rounded-full border border-white/10 bg-white/[0.04] px-3.5 py-1.5 text-xs text-slate-300 xl:flex">
            <span className="flex items-center gap-1.5">
              <Sparkles className="h-3.5 w-3.5 text-amber-300" />
              <strong className="text-white">{gpuCountInDb}</strong> GPUs
            </span>
            <span className="h-3 w-px bg-white/15" />
            <span>
              <strong className="text-white">{presetModelCount}</strong> Models + Live HF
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
