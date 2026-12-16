import React, { useState } from 'react';
import { Terminal, Copy, Check } from 'lucide-react';
import { ContextLength, ModelSpec, QuantCalculation } from '../types';
import { buildRunCommands } from '../lib/calculator';

interface RunCommandsProps {
  model: ModelSpec;
  selectedQuant: QuantCalculation;
  contextLength: ContextLength;
  gpuCount: number;
}

type RuntimeTab = 'ollama' | 'llamaCpp' | 'vllm' | 'transformers';

const TABS: { id: RuntimeTab; label: string; badge: string }[] = [
  { id: 'ollama', label: 'Ollama', badge: 'Easiest' },
  { id: 'llamaCpp', label: 'llama.cpp', badge: 'GGUF' },
  { id: 'vllm', label: 'vLLM', badge: 'Production' },
  { id: 'transformers', label: 'Transformers', badge: 'Python' },
];

export const RunCommands: React.FC<RunCommandsProps> = ({
  model,
  selectedQuant,
  contextLength,
  gpuCount,
}) => {
  const [activeTab, setActiveTab] = useState<RuntimeTab>('ollama');
  const [copied, setCopied] = useState(false);

  const commands = buildRunCommands(model, selectedQuant, contextLength, gpuCount);
  const activeCode = commands[activeTab];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback for non-HTTPS contexts
      const textarea = document.createElement('textarea');
      textarea.value = activeCode;
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand('copy');
      document.body.removeChild(textarea);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <section className="glass-card rounded-3xl p-5 sm:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-sky-400/25 bg-sky-500/20">
            <Terminal className="h-4 w-4 text-sky-200" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-white">4. 1-Click Run Commands</h2>
            <p className="text-xs text-slate-400">
              Tailored for <strong className="text-white">{model.name}</strong> at{' '}
              <code className="text-amber-300">{selectedQuant.quant.id}</code> •{' '}
              {(contextLength / 1024).toFixed(0)}K context
            </p>
          </div>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => {
                setActiveTab(tab.id);
                setCopied(false);
              }}
              className={`flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                activeTab === tab.id
                  ? 'border-violet-400/50 bg-violet-500/25 text-white shadow'
                  : 'border-white/10 bg-white/[0.04] text-slate-400 hover:border-white/25 hover:text-white'
              }`}
            >
              <span>{tab.label}</span>
              <span className="rounded bg-white/10 px-1.5 py-0.5 text-[9px] text-slate-300">
                {tab.badge}
              </span>
            </button>
          ))}
        </div>
      </div>

      <div className="relative overflow-hidden rounded-2xl border border-white/15 bg-black/50">
        <div className="flex items-center justify-between border-b border-white/10 bg-white/[0.03] px-4 py-2">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-400/70" />
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400/70" />
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-400/70" />
            <span className="ml-2 font-mono text-[11px] text-slate-400">
              {activeTab === 'transformers' ? 'run_model.py' : 'terminal'}
            </span>
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-2.5 py-1 text-xs font-medium text-white transition hover:bg-white/20"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-400" />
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
        <pre className="overflow-x-auto p-4 font-mono text-xs leading-relaxed text-violet-100">
          <code>{activeCode}</code>
        </pre>
      </div>
    </section>
  );
};
