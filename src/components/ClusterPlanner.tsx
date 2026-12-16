import React, { useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Gauge,
  HardDrive,
  Network,
  Server,
  Sparkles,
  Terminal,
  Zap,
} from 'lucide-react';
import { HARDWARE_DATABASE } from '../data/hardware';
import { PRESET_MODELS } from '../data/models';
import { CONTEXT_OPTIONS, QUANT_SPECS, calculateClusterFit } from '../lib/calculator';
import { copyToClipboard } from '../lib/clipboard';
import {
  ContextLength,
  HardwareProfile,
  InterconnectType,
  KvCacheDtype,
  ModelSpec,
  QuantId,
} from '../types';

interface ClusterPlannerProps {
  initialModel: ModelSpec;
  initialHardware: HardwareProfile;
}

const NODE_COUNTS: (1 | 2 | 4 | 8)[] = [1, 2, 4, 8];
const BIG_MODEL_IDS = [
  'deepseek-r1-671b',
  'qwen2.5-72b',
  'llama-3.3-70b',
  'deepseek-r1-70b',
  'qwen2.5-coder-32b',
  'qwen3-30b-a3b',
  'gemma-3-27b',
];

export const ClusterPlanner: React.FC<ClusterPlannerProps> = ({
  initialModel,
  initialHardware,
}) => {
  const discreteGpus = useMemo(
    () => HARDWARE_DATABASE.filter((h) => !h.unifiedMemory),
    []
  );
  const appleChips = useMemo(
    () => HARDWARE_DATABASE.filter((h) => h.unifiedMemory),
    []
  );

  const [clusterMode, setClusterMode] = useState<'discrete' | 'apple-cluster'>(
    initialHardware.unifiedMemory ? 'apple-cluster' : 'discrete'
  );
  const [selectedGpu, setSelectedGpu] = useState<HardwareProfile>(
    !initialHardware.unifiedMemory
      ? initialHardware
      : discreteGpus.find((h) => h.id === 'rtx-4090') ?? discreteGpus[0]
  );
  const [selectedApple, setSelectedApple] = useState<HardwareProfile>(
    initialHardware.unifiedMemory
      ? initialHardware
      : appleChips.find((h) => h.id === 'm3-ultra-256') ??
          appleChips.find((h) => h.id === 'm4-max-128') ??
          appleChips[0]
  );
  const [nodeCount, setNodeCount] = useState<1 | 2 | 4 | 8>(2);
  const [interconnect, setInterconnect] = useState<InterconnectType>('nvlink');
  const [model, setModel] = useState<ModelSpec>(
    PRESET_MODELS.find((m) => m.id === 'llama-3.3-70b') ?? initialModel
  );
  const [quantId, setQuantId] = useState<QuantId>('Q4_K_M');
  const [contextLength, setContextLength] = useState<ContextLength>(16384);
  const [kvDtype, setKvDtype] = useState<KvCacheDtype>('FP16');
  const [activeCmdTab, setActiveCmdTab] = useState<'vllm' | 'llamaServer' | 'distributed'>('vllm');
  const [copied, setCopied] = useState<boolean>(false);

  const activeHardware = clusterMode === 'apple-cluster' ? selectedApple : selectedGpu;
  const effectiveInterconnect: InterconnectType =
    clusterMode === 'apple-cluster' ? 'thunderbolt' : interconnect;

  const calc = useMemo(
    () =>
      calculateClusterFit({
        mode: clusterMode,
        hardware: activeHardware,
        nodeCount,
        interconnect: effectiveInterconnect,
        model,
        quantId,
        contextLength,
        kvDtype,
      }),
    [
      clusterMode,
      activeHardware,
      nodeCount,
      effectiveInterconnect,
      model,
      quantId,
      contextLength,
      kvDtype,
    ]
  );

  const quickModels = useMemo(
    () => PRESET_MODELS.filter((m) => BIG_MODEL_IDS.includes(m.id)),
    []
  );

  const activeCommand = calc.commands[activeCmdTab];

  const handleCopy = async () => {
    await copyToClipboard(activeCommand);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const verdictBadgeClass =
    calc.statusColor === 'green'
      ? 'border-emerald-400/40 bg-emerald-500/20 text-emerald-200 glow-green'
      : calc.statusColor === 'yellow'
      ? 'border-amber-400/40 bg-amber-500/20 text-amber-200 glow-yellow'
      : 'border-rose-400/40 bg-rose-500/20 text-rose-200 glow-red';

  const applyPresetRig = (
    rigMode: 'discrete' | 'apple-cluster',
    hwId: string,
    count: 1 | 2 | 4 | 8,
    link: InterconnectType
  ) => {
    setClusterMode(rigMode);
    setNodeCount(count);
    setInterconnect(link);
    const hw = HARDWARE_DATABASE.find((h) => h.id === hwId);
    if (hw) {
      if (rigMode === 'apple-cluster') {
        setSelectedApple(hw);
      } else {
        setSelectedGpu(hw);
      }
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Hero Card */}
      <div className="glass-card rounded-3xl p-5 sm:p-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-[11px] font-medium text-violet-200">
              <Server className="h-3.5 w-3.5 text-amber-300" />
              <span>Multi-GPU &amp; Mac Studio Cluster Planner</span>
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white sm:text-2xl">
              {nodeCount}× {activeHardware.name}{' '}
              <span className="font-normal text-slate-400">running</span>{' '}
              <span className="bg-gradient-to-r from-violet-300 to-amber-200 bg-clip-text text-transparent">
                {model.name} ({quantId})
              </span>
            </h2>
            <p className="text-xs text-slate-300 sm:text-sm">{calc.statusDetail}</p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className={`rounded-2xl border px-4 py-2 text-xs font-bold tracking-wide ${verdictBadgeClass}`}
            >
              {calc.statusLabel}
            </span>
          </div>
        </div>

        {/* Quick Cluster Presets */}
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-white/10 pt-4">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Popular Rigs:
          </span>
          <button
            type="button"
            onClick={() => applyPresetRig('discrete', 'rtx-3090', 2, 'nvlink')}
            className="glass-pill rounded-xl px-2.5 py-1 text-[11px] text-slate-200"
          >
            2× RTX 3090 NVLink (48GB)
          </button>
          <button
            type="button"
            onClick={() => applyPresetRig('discrete', 'rtx-4090', 4, 'pcie')}
            className="glass-pill rounded-xl px-2.5 py-1 text-[11px] text-slate-200"
          >
            4× RTX 4090 PCIe (96GB)
          </button>
          <button
            type="button"
            onClick={() => applyPresetRig('discrete', 'rtx-5090', 4, 'pcie')}
            className="glass-pill rounded-xl px-2.5 py-1 text-[11px] text-slate-200"
          >
            4× RTX 5090 (128GB)
          </button>
          <button
            type="button"
            onClick={() => applyPresetRig('discrete', 'h100-80', 8, 'nvlink')}
            className="glass-pill rounded-xl px-2.5 py-1 text-[11px] text-slate-200"
          >
            8× H100 SXM NVLink (640GB)
          </button>
          <button
            type="button"
            onClick={() => applyPresetRig('apple-cluster', 'm3-ultra-256', 4, 'thunderbolt')}
            className="glass-pill rounded-xl px-2.5 py-1 text-[11px] text-amber-200"
          >
            4× Mac Studio M3 Ultra (1024GB)
          </button>
        </div>
      </div>

      {/* Config Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Left: Cluster Topology */}
        <section className="glass-card space-y-5 rounded-3xl p-5 sm:p-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-400/30 bg-violet-500/20">
                <Cpu className="h-4 w-4 text-violet-200" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-white">1. Cluster Topology</h3>
                <p className="text-xs text-slate-400">
                  Choose GPU array or Apple Mac Studio cluster &amp; interconnect
                </p>
              </div>
            </div>
          </div>

          {/* Topology Mode Toggle */}
          <div className="grid grid-cols-2 gap-2 rounded-2xl border border-white/10 bg-black/30 p-1">
            <button
              type="button"
              onClick={() => setClusterMode('discrete')}
              className={`rounded-xl px-3 py-2 text-xs font-semibold transition ${
                clusterMode === 'discrete'
                  ? 'bg-gradient-to-r from-violet-500/75 to-fuchsia-500/65 text-white shadow'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              Discrete Multi-GPU Rig
            </button>
            <button
              type="button"
              onClick={() => setClusterMode('apple-cluster')}
              className={`rounded-xl px-3 py-2 text-xs font-semibold transition ${
                clusterMode === 'apple-cluster'
                  ? 'bg-gradient-to-r from-violet-500/75 via-fuchsia-500/65 to-amber-500/70 text-white shadow'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              Apple Mac Studio Cluster
            </button>
          </div>

          {/* Hardware Selector */}
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">
              {clusterMode === 'apple-cluster'
                ? 'Mac Studio / Apple Silicon Node'
                : 'GPU Model (63-GPU Database)'}
            </label>
            <select
              value={activeHardware.id}
              onChange={(e) => {
                const list = clusterMode === 'apple-cluster' ? appleChips : discreteGpus;
                const found = list.find((h) => h.id === e.target.value);
                if (found) {
                  if (clusterMode === 'apple-cluster') setSelectedApple(found);
                  else setSelectedGpu(found);
                }
              }}
              className="w-full rounded-2xl border border-white/15 bg-black/50 px-3.5 py-2.5 text-sm text-white outline-none focus:border-violet-400/60"
            >
              {(clusterMode === 'apple-cluster' ? appleChips : discreteGpus).map((hw) => (
                <option key={hw.id} value={hw.id} className="bg-[#0d0a1a] text-white">
                  {hw.name} — {hw.vramGb} GB · {hw.bandwidthGbS} GB/s
                </option>
              ))}
            </select>
          </div>

          {/* GPU / Node Count */}
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">
              {clusterMode === 'apple-cluster' ? 'Cluster Nodes' : 'GPU Count (Tensor Parallel)'}
            </label>
            <div className="grid grid-cols-4 gap-2">
              {NODE_COUNTS.map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => setNodeCount(n)}
                  className={`rounded-xl border py-2 font-mono text-xs font-bold transition ${
                    nodeCount === n
                      ? 'border-violet-400/60 bg-violet-500/30 text-white shadow-md shadow-violet-950/50'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                  }`}
                >
                  {n}×
                </button>
              ))}
            </div>
          </div>

          {/* Interconnect */}
          <div className="space-y-1.5">
            <label className="flex items-center gap-1.5 text-xs font-medium text-slate-300">
              <Network className="h-3.5 w-3.5 text-amber-300" />
              <span>Interconnect Fabric</span>
            </label>
            {clusterMode === 'apple-cluster' ? (
              <div className="glass-subcard rounded-2xl p-3 text-xs text-slate-300">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">Thunderbolt 5 / RDMA (JACCL)</span>
                  <span className="font-mono text-amber-300">~82% TP scaling</span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Mac Studio nodes connected over 80–120 Gbps Thunderbolt 5 ring/mesh for MLX
                  Distributed or llama.cpp RPC.
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={() => setInterconnect('nvlink')}
                  className={`rounded-2xl border p-3 text-left transition ${
                    interconnect === 'nvlink'
                      ? 'border-emerald-400/50 bg-emerald-500/15 text-white'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.07]'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs font-bold">
                    <span>NVLink / NVSwitch</span>
                    <span className="font-mono text-emerald-300">~92%</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-400">
                    High-speed P2P all-reduce (3090 NVLink, A100/H100 SXM)
                  </p>
                </button>
                <button
                  type="button"
                  onClick={() => setInterconnect('pcie')}
                  className={`rounded-2xl border p-3 text-left transition ${
                    interconnect === 'pcie'
                      ? 'border-amber-400/50 bg-amber-500/15 text-white'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.07]'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs font-bold">
                    <span>PCIe Gen4 / Gen5</span>
                    <span className="font-mono text-amber-300">~78%</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-400">
                    Standard consumer multi-GPU (RTX 4090 / 5090 / RX 7900)
                  </p>
                </button>
              </div>
            )}
          </div>
        </section>

        {/* Right: Target Model & Precision */}
        <section className="glass-card space-y-5 rounded-3xl p-5 sm:p-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-400/30 bg-amber-500/20">
              <Sparkles className="h-4 w-4 text-amber-200" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">2. Target Model &amp; Serving Config</h3>
              <p className="text-xs text-slate-400">
                Test frontier 32B–671B models across your pooled VRAM
              </p>
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">Model</label>
            <select
              value={model.id}
              onChange={(e) => {
                const found = PRESET_MODELS.find((m) => m.id === e.target.value);
                if (found) setModel(found);
              }}
              className="w-full rounded-2xl border border-white/15 bg-black/50 px-3.5 py-2.5 text-sm text-white outline-none focus:border-violet-400/60"
            >
              {!PRESET_MODELS.some((m) => m.id === model.id) && (
                <option value={model.id} className="bg-[#0d0a1a] text-white">
                  {model.name} ({model.totalParamsB}B · Live HF)
                </option>
              )}
              {PRESET_MODELS.map((m) => (
                <option key={m.id} value={m.id} className="bg-[#0d0a1a] text-white">
                  {m.name} ({m.totalParamsB}B{m.numLocalExperts ? ` · MoE ${m.activeParamsB}B active` : ''})
                </option>
              ))}
            </select>
            <div className="flex flex-wrap gap-1.5 pt-1">
              {quickModels.map((qm) => (
                <button
                  key={qm.id}
                  type="button"
                  onClick={() => setModel(qm)}
                  className={`rounded-lg border px-2 py-0.5 text-[11px] transition ${
                    model.id === qm.id
                      ? 'border-violet-400/50 bg-violet-500/25 text-white'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                  }`}
                >
                  {qm.name}
                </button>
              ))}
            </div>
          </div>

          {/* Quantization Selector */}
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">Quantization Precision</label>
            <div className="grid grid-cols-5 gap-1.5">
              {QUANT_SPECS.map((q) => (
                <button
                  key={q.id}
                  type="button"
                  onClick={() => setQuantId(q.id)}
                  className={`rounded-xl border py-2 font-mono text-xs font-semibold transition ${
                    quantId === q.id
                      ? 'border-amber-400/60 bg-amber-500/25 text-amber-100'
                      : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                  }`}
                >
                  {q.id}
                </button>
              ))}
            </div>
          </div>

          {/* Context & KV Cache */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300">Context Length</label>
              <div className="grid grid-cols-4 gap-1.5">
                {CONTEXT_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setContextLength(opt.value)}
                    className={`rounded-xl border py-1.5 font-mono text-xs transition ${
                      contextLength === opt.value
                        ? 'border-violet-400/60 bg-violet-500/25 text-white'
                        : 'border-white/10 bg-white/[0.04] text-slate-300'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300">KV Cache Precision</label>
              <div className="grid grid-cols-2 gap-1.5">
                {(['FP16', 'Q8_0'] as KvCacheDtype[]).map((dt) => (
                  <button
                    key={dt}
                    type="button"
                    onClick={() => setKvDtype(dt)}
                    className={`rounded-xl border py-1.5 font-mono text-xs transition ${
                      kvDtype === dt
                        ? 'border-violet-400/60 bg-violet-500/25 text-white'
                        : 'border-white/10 bg-white/[0.04] text-slate-300'
                    }`}
                  >
                    {dt}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Cluster Telemetry Metrics */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
            <HardDrive className="h-3.5 w-3.5 text-violet-300" />
            <span>Pooled VRAM</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-white">
            {calc.pooledRawVramGb} GB
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            {calc.pooledUsableVramGb.toFixed(1)} GB usable ({calc.totalMemoryGb.toFixed(1)} GB needed)
          </div>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
            <Gauge className="h-3.5 w-3.5 text-amber-300" />
            <span>Aggregate BW</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-amber-200">
            {Math.round(calc.aggregateBandwidthGbS).toLocaleString()} GB/s
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            {Math.round(calc.scalingEfficiency * 100)}% TP scaling ({effectiveInterconnect.toUpperCase()})
          </div>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
            <Zap className="h-3.5 w-3.5 text-emerald-300" />
            <span>Est. Speed</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-emerald-300">
            {calc.estTokensPerSec > 0 ? `~${calc.estTokensPerSec.toFixed(1)} t/s` : 'OOM'}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            Single-stream decode ({model.activeParamsB}B active)
          </div>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
            <Server className="h-3.5 w-3.5 text-sky-300" />
            <span>Cluster Power</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-sky-200">
            {calc.totalTdpWatts.toLocaleString()} W
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            ~{calc.perGpuLoadGb.toFixed(1)} GB load per {clusterMode === 'apple-cluster' ? 'node' : 'GPU'}
          </div>
        </div>
      </div>

      {/* Per-GPU / Per-Node Visual Allocation Grid */}
      <section className="glass-card rounded-3xl p-5 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-white">
              Per-{clusterMode === 'apple-cluster' ? 'Node' : 'GPU'} Tensor-Parallel Shard Allocation
            </h3>
            <p className="text-xs text-slate-400">
              Weights ({calc.weightsGb.toFixed(1)} GB) + KV Cache ({calc.kvCacheGb.toFixed(1)} GB) +
              Runtime &amp; All-Reduce Buffers ({calc.overheadGb.toFixed(1)} GB) sharded evenly across{' '}
              {nodeCount}× {activeHardware.name}
            </p>
          </div>
          <span className="font-mono text-xs text-slate-300">
            {calc.perGpuUsagePercent.toFixed(0)}% per-device utilization
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {Array.from({ length: nodeCount }, (_, idx) => {
            const pct = Math.min(100, calc.perGpuUsagePercent);
            const barColor =
              calc.perGpuUsagePercent > 100
                ? 'from-rose-500 to-red-600'
                : calc.perGpuUsagePercent > 90
                ? 'from-amber-400 to-orange-500'
                : 'from-violet-500 via-fuchsia-500 to-amber-400';

            return (
              <div key={idx} className="glass-subcard rounded-2xl p-3.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono font-semibold text-white">
                    {clusterMode === 'apple-cluster' ? `Node ${idx + 1}` : `GPU ${idx}`}
                  </span>
                  <span className="font-mono text-[11px] text-slate-300">
                    {calc.perGpuLoadGb.toFixed(1)} / {calc.perGpuUsableVramGb.toFixed(1)} GB
                  </span>
                </div>
                <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-black/50">
                  <div
                    style={{ width: `${pct}%` }}
                    className={`h-full rounded-full bg-gradient-to-r ${barColor} transition-all duration-300`}
                  />
                </div>
                <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-400">
                  <span>{activeHardware.name}</span>
                  <span className="font-mono">{calc.perGpuUsagePercent.toFixed(0)}%</span>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Multi-GPU Launch Commands */}
      <section className="glass-card rounded-3xl p-5 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-400/30 bg-amber-500/20">
              <Terminal className="h-4 w-4 text-amber-200" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">
                Exact Multi-GPU &amp; Cluster Launch Commands
              </h3>
              <p className="text-xs text-slate-400">
                Pre-configured with <code className="text-violet-300">--tensor-parallel-size</code>{' '}
                and <code className="text-amber-300">--tensor-split</code>
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 rounded-xl border border-white/10 bg-black/40 p-1">
            <button
              type="button"
              onClick={() => {
                setActiveCmdTab('vllm');
                setCopied(false);
              }}
              className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                activeCmdTab === 'vllm'
                  ? 'bg-violet-500/40 text-white'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              vLLM
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveCmdTab('llamaServer');
                setCopied(false);
              }}
              className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                activeCmdTab === 'llamaServer'
                  ? 'bg-violet-500/40 text-white'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              llama-server
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveCmdTab('distributed');
                setCopied(false);
              }}
              className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                activeCmdTab === 'distributed'
                  ? 'bg-violet-500/40 text-white'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {clusterMode === 'apple-cluster' ? 'MLX Distributed' : 'SGLang TP'}
            </button>
          </div>
        </div>

        <div className="relative">
          <pre className="overflow-x-auto rounded-2xl border border-white/15 bg-black/60 p-4 pr-24 font-mono text-xs leading-relaxed text-amber-100">
            {activeCommand}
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
      </section>
    </div>
  );
};
