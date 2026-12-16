import React, { useMemo, useRef, useState } from 'react';
import {
  Activity,
  Check,
  Copy,
  Download,
  Search,
  Sparkles,
  Terminal,
  Trash2,
  Upload,
} from 'lucide-react';
import { COMMUNITY_BENCHMARKS } from '../data/benchmarks';
import { copyToClipboard } from '../lib/clipboard';
import { BenchmarkEntry, BenchmarkRuntime, HardwareVendor, QuantId } from '../types';

type SortKey = 'tokensPerSec' | 'vramGb' | 'measuredBandwidthGbS';

function inferVendor(gpuName: string): HardwareVendor {
  const low = gpuName.toLowerCase();
  if (low.includes('apple') || low.includes('m1') || low.includes('m2') || low.includes('m3') || low.includes('m4')) {
    return 'Apple';
  }
  if (low.includes('nvidia') || low.includes('rtx') || low.includes('gtx') || low.includes('h100') || low.includes('a100')) {
    return 'NVIDIA';
  }
  if (low.includes('amd') || low.includes('radeon') || low.includes('rx ')) {
    return 'AMD';
  }
  return 'Custom';
}

function parseImportedBenchmarkJson(rawText: string): BenchmarkEntry[] {
  const parsed = JSON.parse(rawText);

  // Format A: Standardized modelfit_benchmark.json payload from `modelfit bench`
  if (parsed && typeof parsed === 'object' && Array.isArray(parsed.results)) {
    const hw = parsed.hardware ?? {};
    const gpuName = String(hw.gpu_name || 'Local Machine');
    const vramGb = Number(hw.vram_gb || 0) * Math.max(1, Number(hw.gpu_count || 1));
    const systemRamGb = Number(hw.system_ram_gb || 16);
    const osName = String(parsed.os || 'Local OS');
    const timestamp = String(parsed.timestamp || new Date().toISOString()).slice(0, 10);
    const measuredBw =
      typeof parsed.local_metrics?.effective_gpu_bandwidth_gb_s === 'number'
        ? parsed.local_metrics.effective_gpu_bandwidth_gb_s
        : typeof parsed.local_metrics?.ram_copy_bandwidth_gb_s === 'number'
        ? parsed.local_metrics.ram_copy_bandwidth_gb_s
        : undefined;

    return parsed.results.map((r: Record<string, unknown>, idx: number) => ({
      id: `local-${Date.now()}-${idx}`,
      gpuName,
      vendor: inferVendor(gpuName),
      vramGb,
      systemRamGb,
      modelName: String(r.model_name || r.repo_id || 'Local Benchmark'),
      repoId: String(r.repo_id || 'local/benchmark'),
      quant: (String(r.quant || 'Q4_K_M') as QuantId),
      contextLength: Number(r.context_length || 8192),
      runtime: (String(r.runtime || 'ModelFit CLI') as BenchmarkRuntime),
      tokensPerSec: Number(r.tokens_per_sec || 0),
      promptTokPerSec:
        typeof r.prompt_tok_per_sec === 'number' ? r.prompt_tok_per_sec : undefined,
      measuredBandwidthGbS: measuredBw,
      os: osName,
      submittedAt: timestamp,
      isLocalImport: true,
      notes: String(r.notes || 'Imported from modelfit_benchmark.json'),
    }));
  }

  // Format B: Direct array of BenchmarkEntry objects
  if (Array.isArray(parsed)) {
    return parsed.map((item, idx) => ({
      id: `local-${Date.now()}-${idx}`,
      gpuName: String(item.gpuName || item.gpu_name || 'Local PC'),
      vendor: inferVendor(String(item.gpuName || item.gpu_name || '')),
      vramGb: Number(item.vramGb || item.vram_gb || 8),
      systemRamGb: Number(item.systemRamGb || item.system_ram_gb || 16),
      modelName: String(item.modelName || item.model_name || 'Local Model'),
      repoId: String(item.repoId || item.repo_id || 'local/model'),
      quant: (String(item.quant || 'Q4_K_M') as QuantId),
      contextLength: Number(item.contextLength || item.context_length || 8192),
      runtime: (String(item.runtime || 'ModelFit CLI') as BenchmarkRuntime),
      tokensPerSec: Number(item.tokensPerSec || item.tokens_per_sec || 0),
      measuredBandwidthGbS: item.measuredBandwidthGbS
        ? Number(item.measuredBandwidthGbS)
        : undefined,
      os: String(item.os || 'Local'),
      submittedAt: String(item.submittedAt || new Date().toISOString().slice(0, 10)),
      isLocalImport: true,
      notes: item.notes ? String(item.notes) : 'Imported local benchmark',
    }));
  }

  throw new Error('Unrecognized JSON schema. Export via `python cli/modelfit_cli.py bench`.');
}

export const BenchmarksView: React.FC = () => {
  const [localEntries, setLocalEntries] = useState<BenchmarkEntry[]>([]);
  const [search, setSearch] = useState<string>('');
  const [vendorFilter, setVendorFilter] = useState<'All' | HardwareVendor>('All');
  const [runtimeFilter, setRuntimeFilter] = useState<'All' | BenchmarkRuntime>('All');
  const [sortBy, setSortBy] = useState<SortKey>('tokensPerSec');
  const [importError, setImportError] = useState<string | null>(null);
  const [importSuccess, setImportSuccess] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const allEntries = useMemo(
    () => [...localEntries, ...COMMUNITY_BENCHMARKS],
    [localEntries]
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allEntries
      .filter((entry) => {
        if (vendorFilter !== 'All' && entry.vendor !== vendorFilter) return false;
        if (runtimeFilter !== 'All' && entry.runtime !== runtimeFilter) return false;
        if (!q) return true;
        return (
          entry.gpuName.toLowerCase().includes(q) ||
          entry.modelName.toLowerCase().includes(q) ||
          entry.repoId.toLowerCase().includes(q) ||
          entry.runtime.toLowerCase().includes(q) ||
          entry.quant.toLowerCase().includes(q)
        );
      })
      .sort((a, b) => {
        // Keep local imported benchmarks at top when searching/comparing, or sort strictly by metric
        if (sortBy === 'tokensPerSec') return b.tokensPerSec - a.tokensPerSec;
        if (sortBy === 'vramGb') return b.vramGb - a.vramGb;
        return (b.measuredBandwidthGbS ?? 0) - (a.measuredBandwidthGbS ?? 0);
      });
  }, [allEntries, search, vendorFilter, runtimeFilter, sortBy]);

  const maxTokS = useMemo(
    () => Math.max(1, ...filtered.map((e) => e.tokensPerSec)),
    [filtered]
  );

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setImportError(null);
    setImportSuccess(null);

    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result || '');
        const imported = parseImportedBenchmarkJson(text);
        if (imported.length === 0) {
          setImportError('No benchmark results found inside the JSON file.');
          return;
        }
        setLocalEntries((prev) => [...imported, ...prev]);
        setImportSuccess(
          `Imported ${imported.length} local benchmark result${
            imported.length > 1 ? 's' : ''
          } from ${file.name}`
        );
      } catch (err) {
        setImportError(err instanceof Error ? err.message : 'Failed to parse JSON file.');
      }
    };
    reader.readAsText(file);
    event.target.value = '';
  };

  const handleCopyBenchCmd = async () => {
    await copyToClipboard('python cli/modelfit_cli.py bench');
    setCopiedCmd(true);
    setTimeout(() => setCopiedCmd(false), 1800);
  };

  const handleExportSample = () => {
    const sample = {
      schema_version: '0.3.0',
      timestamp: new Date().toISOString(),
      os: 'Windows 11',
      hardware: {
        gpu_name: 'NVIDIA RTX 5050 Laptop (8GB)',
        vram_gb: 8.0,
        system_ram_gb: 16.0,
        bandwidth_gb_s: 384.0,
        gpu_count: 1,
      },
      local_metrics: {
        ram_copy_bandwidth_gb_s: 42.6,
        effective_gpu_bandwidth_gb_s: 332.0,
      },
      results: [
        {
          model_name: 'Qwen 2.5 7B Instruct',
          repo_id: 'Qwen/Qwen2.5-7B-Instruct',
          quant: 'Q4_K_M',
          context_length: 8192,
          runtime: 'ModelFit CLI',
          tokens_per_sec: 56.4,
          notes: 'Sample local benchmark export',
        },
      ],
    };
    const blob = new Blob([JSON.stringify(sample, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'modelfit_benchmark.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="glass-card rounded-3xl p-5 sm:p-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-[11px] font-medium text-violet-200">
              <Activity className="h-3.5 w-3.5 text-amber-300" />
              <span>Crowdsourced Local AI Benchmarks</span>
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white sm:text-2xl">
              Real-World <span className="bg-gradient-to-r from-violet-300 to-amber-200 bg-clip-text text-transparent">tok/s</span> Reference Database
            </h2>
            <p className="text-xs text-slate-300 sm:text-sm">
              Compare {COMMUNITY_BENCHMARKS.length} community benchmarks across RTX 30/40/50, AMD
              Radeon, and Apple M2/M3/M4 — or import your own{' '}
              <code className="text-amber-200">modelfit_benchmark.json</code> side-by-side.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-2 rounded-2xl border border-violet-400/50 bg-gradient-to-r from-violet-500/75 to-fuchsia-500/65 px-4 py-2.5 text-xs font-bold text-white shadow-lg shadow-violet-950/50 transition hover:brightness-110"
            >
              <Upload className="h-4 w-4" />
              <span>Import Local Benchmark JSON</span>
            </button>
            <button
              type="button"
              onClick={handleExportSample}
              className="glass-pill flex items-center gap-1.5 rounded-2xl px-3.5 py-2.5 text-xs font-medium text-slate-200"
              title="Download sample modelfit_benchmark.json"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Sample JSON</span>
            </button>
            {localEntries.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setLocalEntries([]);
                  setImportSuccess(null);
                }}
                className="glass-pill flex items-center gap-1.5 rounded-2xl px-3 py-2.5 text-xs font-medium text-rose-200"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Clear Local ({localEntries.length})</span>
              </button>
            )}
          </div>
        </div>

        {/* CLI Bench Helper Strip */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/10 bg-black/40 px-4 py-3">
          <div className="flex items-center gap-2.5 text-xs text-slate-300">
            <Terminal className="h-4 w-4 text-amber-300" />
            <span>Generate your own benchmark file locally:</span>
            <code className="rounded-lg bg-white/10 px-2 py-0.5 font-mono text-amber-200">
              python cli/modelfit_cli.py bench
            </code>
          </div>
          <button
            type="button"
            onClick={handleCopyBenchCmd}
            className="glass-pill flex items-center gap-1.5 rounded-xl px-2.5 py-1 text-[11px] font-medium text-white"
          >
            {copiedCmd ? (
              <>
                <Check className="h-3 w-3 text-emerald-300" />
                <span className="text-emerald-300">Copied!</span>
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" />
                <span>Copy CLI</span>
              </>
            )}
          </button>
        </div>

        {importError && (
          <div className="mt-3 rounded-2xl border border-rose-400/40 bg-rose-500/15 px-4 py-2.5 text-xs text-rose-200">
            {importError}
          </div>
        )}
        {importSuccess && (
          <div className="mt-3 flex items-center gap-2 rounded-2xl border border-emerald-400/40 bg-emerald-500/15 px-4 py-2.5 text-xs text-emerald-200">
            <Sparkles className="h-3.5 w-3.5" />
            <span>{importSuccess}</span>
          </div>
        )}
      </div>

      {/* Filters & Search */}
      <div className="glass-card flex flex-col gap-3 rounded-3xl p-4 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search GPU (RTX 4090, M4 Max), model (Qwen 32B), runtime..."
            className="w-full rounded-2xl border border-white/15 bg-black/45 py-2 pl-10 pr-4 text-xs text-white placeholder-slate-400 outline-none focus:border-violet-400/60"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Vendor Filter */}
          <div className="flex items-center gap-1 rounded-xl border border-white/10 bg-black/35 p-1">
            {(['All', 'NVIDIA', 'Apple', 'AMD'] as const).map((v) => (
              <button
                key={v}
                type="button"
                onClick={() => setVendorFilter(v)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                  vendorFilter === v
                    ? 'bg-violet-500/40 text-white'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {v}
              </button>
            ))}
          </div>

          {/* Runtime Filter */}
          <select
            value={runtimeFilter}
            onChange={(e) => setRuntimeFilter(e.target.value as 'All' | BenchmarkRuntime)}
            className="rounded-xl border border-white/15 bg-black/45 px-3 py-1.5 text-xs text-white outline-none"
          >
            <option value="All" className="bg-[#0d0a1a]">
              All Runtimes
            </option>
            <option value="llama.cpp" className="bg-[#0d0a1a]">
              llama.cpp
            </option>
            <option value="Ollama" className="bg-[#0d0a1a]">
              Ollama
            </option>
            <option value="vLLM" className="bg-[#0d0a1a]">
              vLLM
            </option>
            <option value="MLX" className="bg-[#0d0a1a]">
              MLX
            </option>
            <option value="ModelFit CLI" className="bg-[#0d0a1a]">
              ModelFit CLI
            </option>
          </select>

          {/* Sort */}
          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as SortKey)}
            className="rounded-xl border border-white/15 bg-black/45 px-3 py-1.5 text-xs text-white outline-none"
          >
            <option value="tokensPerSec" className="bg-[#0d0a1a]">
              Sort: Fastest tok/s
            </option>
            <option value="measuredBandwidthGbS" className="bg-[#0d0a1a]">
              Sort: Bandwidth (GB/s)
            </option>
            <option value="vramGb" className="bg-[#0d0a1a]">
              Sort: VRAM Size
            </option>
          </select>
        </div>
      </div>

      {/* Benchmark Table / Cards */}
      <div className="glass-card overflow-hidden rounded-3xl">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 bg-white/[0.03] text-[11px] uppercase tracking-wider text-slate-400">
                <th className="px-5 py-3.5">Hardware</th>
                <th className="px-4 py-3.5">Model &amp; Quant</th>
                <th className="px-4 py-3.5">Runtime</th>
                <th className="px-4 py-3.5">Decode Speed</th>
                <th className="px-4 py-3.5 text-right">Est. BW</th>
                <th className="px-5 py-3.5">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.07]">
              {filtered.map((entry) => {
                const barWidth = Math.max(6, (entry.tokensPerSec / maxTokS) * 100);
                return (
                  <tr
                    key={entry.id}
                    className={`transition hover:bg-white/[0.04] ${
                      entry.isLocalImport ? 'bg-violet-500/15' : ''
                    }`}
                  >
                    <td className="px-5 py-3.5">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-white">{entry.gpuName}</span>
                        {entry.isLocalImport && (
                          <span className="rounded-full border border-emerald-400/50 bg-emerald-500/20 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-emerald-200">
                            Your PC
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-400">
                        {entry.vramGb} GB VRAM · {entry.systemRamGb} GB RAM · {entry.os}
                      </div>
                    </td>

                    <td className="px-4 py-3.5">
                      <div className="font-semibold text-slate-100">{entry.modelName}</div>
                      <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-slate-400">
                        <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">
                          {entry.quant}
                        </span>
                        <span>{(entry.contextLength / 1024).toFixed(0)}K ctx</span>
                      </div>
                    </td>

                    <td className="px-4 py-3.5">
                      <span className="rounded-xl border border-white/15 bg-white/[0.06] px-2.5 py-1 font-mono text-[11px] text-violet-200">
                        {entry.runtime}
                      </span>
                    </td>

                    <td className="px-4 py-3.5">
                      <div className="flex items-center gap-2.5">
                        <span className="w-20 font-mono text-sm font-bold text-amber-200">
                          {entry.tokensPerSec.toFixed(1)} t/s
                        </span>
                        <div className="h-2 w-28 overflow-hidden rounded-full bg-black/50">
                          <div
                            style={{ width: `${barWidth}%` }}
                            className={`h-full rounded-full ${
                              entry.isLocalImport
                                ? 'bg-gradient-to-r from-emerald-400 to-teal-300'
                                : 'bg-gradient-to-r from-violet-500 to-amber-400'
                            }`}
                          />
                        </div>
                      </div>
                      {entry.promptTokPerSec && (
                        <div className="mt-0.5 text-[10px] text-slate-400">
                          Prompt eval: {entry.promptTokPerSec.toLocaleString()} t/s
                        </div>
                      )}
                    </td>

                    <td className="px-4 py-3.5 text-right font-mono text-slate-200">
                      {entry.measuredBandwidthGbS
                        ? `${Math.round(entry.measuredBandwidthGbS)} GB/s`
                        : '—'}
                    </td>

                    <td className="px-5 py-3.5 text-[11px] text-slate-400">
                      {entry.notes || entry.submittedAt}
                    </td>
                  </tr>
                );
              })}

              {filtered.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-5 py-10 text-center text-sm text-slate-400">
                    No benchmarks match your filter. Try clearing the search query.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
