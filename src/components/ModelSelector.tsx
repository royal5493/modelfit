import React, { useMemo, useState } from 'react';
import {
  Search,
  Sparkles,
  Loader2,
  AlertCircle,
  CheckCircle2,
  Layers,
  ExternalLink,
  Boxes,
} from 'lucide-react';
import { ModelCategory, ModelSpec } from '../types';
import { MODEL_CATEGORIES, PRESET_MODELS } from '../data/models';
import { fetchHuggingFaceModel } from '../lib/huggingface';

interface ModelSelectorProps {
  selectedModel: ModelSpec;
  onSelectModel: (model: ModelSpec) => void;
}

export const ModelSelector: React.FC<ModelSelectorProps> = ({
  selectedModel,
  onSelectModel,
}) => {
  const [hfInput, setHfInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastFetchedId, setLastFetchedId] = useState<string | null>(null);
  const [activeCategory, setActiveCategory] = useState<'All' | ModelCategory>('All');

  const filteredPresets = useMemo(() => {
    if (activeCategory === 'All') return PRESET_MODELS;
    return PRESET_MODELS.filter((m) => m.categories?.includes(activeCategory));
  }, [activeCategory]);

  const handleFetch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!hfInput.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const model = await fetchHuggingFaceModel(hfInput);
      onSelectModel(model);
      setLastFetchedId(model.repoId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch Hugging Face config.json');
    } finally {
      setLoading(false);
    }
  };

  const isMoe = Boolean(selectedModel.numLocalExperts && selectedModel.numLocalExperts > 1);
  const gqaRatio = Math.max(
    1,
    Math.round(selectedModel.numAttentionHeads / Math.max(1, selectedModel.numKeyValueHeads))
  );

  return (
    <section className="glass-card rounded-3xl p-5 sm:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-violet-400/25 bg-violet-500/20">
            <Boxes className="h-4 w-4 text-violet-200" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-white">1. Select or Fetch Any Hugging Face Model</h2>
            <p className="text-xs text-slate-400">
              Live <code className="text-violet-300">config.json</code> parser extracts GQA, layers, hidden size &amp; MoE experts
            </p>
          </div>
        </div>
        <a
          href={`https://huggingface.co/${selectedModel.repoId}`}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-xs text-slate-300 transition hover:border-white/25 hover:text-white"
        >
          <span className="font-mono">{selectedModel.repoId}</span>
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>

      {/* Live HF Lookup Bar */}
      <form onSubmit={handleFetch} className="mb-4 flex flex-col gap-2 sm:flex-row">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={hfInput}
            onChange={(e) => setHfInput(e.target.value)}
            placeholder="Paste HF repo ID or URL (e.g. Qwen/Qwen2.5-7B-Instruct)"
            className="w-full rounded-2xl border border-white/15 bg-black/30 py-2.5 pl-10 pr-4 font-mono text-sm text-white placeholder-slate-500 outline-none backdrop-blur-md transition focus:border-violet-400/60 focus:ring-2 focus:ring-violet-500/25"
          />
        </div>
        <button
          type="submit"
          disabled={loading || !hfInput.trim()}
          className="inline-flex items-center justify-center gap-2 rounded-2xl border border-violet-300/30 bg-gradient-to-r from-violet-600/80 via-fuchsia-600/75 to-amber-500/75 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-violet-900/40 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Fetching...</span>
            </>
          ) : (
            <>
              <Sparkles className="h-4 w-4" />
              <span>Fetch Live</span>
            </>
          )}
        </button>
      </form>

      {error && (
        <div className="mb-4 flex items-start gap-2.5 rounded-2xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {lastFetchedId && selectedModel.isLiveFetched && !error && (
        <div className="mb-4 flex items-center gap-2 rounded-2xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>
            Live <code className="font-mono">config.json</code> parsed for{' '}
            <strong className="text-white">{selectedModel.repoId}</strong> ({selectedModel.totalParamsB}B params)
          </span>
        </div>
      )}

      {/* Pre-loaded Trending Models Grid */}
      <div className="mb-4">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Trending Pre-Loaded Models (1-Click)
          </span>
          <span className="text-[11px] text-slate-500">
            {filteredPresets.length} / {PRESET_MODELS.length} verified configs
          </span>
        </div>
        <div className="mb-2.5 flex flex-wrap gap-1.5">
          {MODEL_CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setActiveCategory(cat)}
              className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium transition ${
                activeCategory === cat
                  ? 'border border-violet-400/50 bg-violet-500/20 text-violet-100'
                  : 'border border-white/10 bg-white/[0.04] text-slate-400 hover:border-white/20 hover:text-white'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
        <div className="grid max-h-64 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2">
          {filteredPresets.map((m) => {
            const active = selectedModel.id === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setError(null);
                  onSelectModel(m);
                }}
                className={`group flex flex-col rounded-2xl border p-3 text-left transition ${
                  active
                    ? 'border-violet-400/55 bg-violet-500/20 shadow-lg shadow-violet-950/50'
                    : 'border-white/10 bg-white/[0.035] hover:border-white/25 hover:bg-white/[0.07]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs font-semibold text-white">{m.name}</span>
                  <span className="shrink-0 rounded-md bg-white/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-200">
                    {m.totalParamsB}B
                  </span>
                </div>
                <div className="mt-1.5 flex flex-wrap items-center gap-1">
                  <span className="text-[10px] text-slate-400">{m.provider}</span>
                  {m.tags?.slice(0, 2).map((tag) => (
                    <span
                      key={tag}
                      className={`rounded-full px-1.5 py-0.5 text-[9px] font-medium ${
                        tag.includes('MoE')
                          ? 'bg-amber-500/20 text-amber-200'
                          : 'bg-white/10 text-slate-300'
                      }`}
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Extracted Architecture Inspector */}
      <div className="glass-subcard rounded-2xl p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Layers className="h-3.5 w-3.5 text-violet-300" />
            <span>Extracted Architecture</span>
          </div>
          <span className="rounded-md bg-white/10 px-2 py-0.5 font-mono text-[10px] text-violet-200">
            {selectedModel.architecture ?? 'Transformer'}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
          <div className="rounded-xl bg-black/25 p-2">
            <div className="text-[10px] text-slate-400">Total / Active</div>
            <div className="mt-0.5 font-mono font-semibold text-white">
              {selectedModel.totalParamsB}B
              {isMoe && (
                <span className="text-amber-300"> / {selectedModel.activeParamsB}B</span>
              )}
            </div>
          </div>
          <div className="rounded-xl bg-black/25 p-2">
            <div className="text-[10px] text-slate-400">Layers × Hidden</div>
            <div className="mt-0.5 font-mono font-semibold text-white">
              {selectedModel.numHiddenLayers} × {selectedModel.hiddenSize}
            </div>
          </div>
          <div className="rounded-xl bg-black/25 p-2">
            <div className="text-[10px] text-slate-400">Attention (Q / KV)</div>
            <div className="mt-0.5 font-mono font-semibold text-white">
              {selectedModel.numAttentionHeads} / {selectedModel.numKeyValueHeads}{' '}
              <span className="text-[10px] text-violet-300">
                {selectedModel.kvLoraRank
                  ? '(MLA)'
                  : gqaRatio > 1
                  ? `(${gqaRatio}:1 GQA)`
                  : '(MHA)'}
              </span>
            </div>
          </div>
          <div className="rounded-xl bg-black/25 p-2">
            <div className="text-[10px] text-slate-400">
              {isMoe ? 'MoE Experts' : 'Max Context'}
            </div>
            <div className="mt-0.5 font-mono font-semibold text-white">
              {isMoe
                ? `${selectedModel.numExpertsPerTok} / ${selectedModel.numLocalExperts} active`
                : `${Math.round(selectedModel.maxPositionEmbeddings / 1024)}K tokens`}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
