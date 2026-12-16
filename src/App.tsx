import { useEffect, useMemo, useState } from 'react';
import { Terminal, X, Sparkles, Cpu, Layers } from 'lucide-react';
import { HARDWARE_DATABASE } from './data/hardware';
import { PRESET_MODELS } from './data/models';
import { calculateFitMatrix, getRecommendedQuant } from './lib/calculator';
import { fetchHuggingFaceModel } from './lib/huggingface';
import {
  AppMode,
  ContextLength,
  HardwareProfile,
  KvCacheDtype,
  ModelSpec,
  QuantId,
} from './types';
import { Header } from './components/Header';
import { ModelSelector } from './components/ModelSelector';
import { HardwareSelector } from './components/HardwareSelector';
import { FitMatrix } from './components/FitMatrix';
import { RunCommands } from './components/RunCommands';
import { ReverseSearch } from './components/ReverseSearch';
import { FineTuneCalculator } from './components/FineTuneCalculator';
import { ClusterPlanner } from './components/ClusterPlanner';
import { BenchmarksView } from './components/BenchmarksView';
import { BeginnerGuideModal } from './components/BeginnerGuideModal';

function guessBandwidthFromVram(vramGb: number): number {
  if (vramGb >= 48) return 960;
  if (vramGb >= 24) return 900;
  if (vramGb >= 16) return 600;
  if (vramGb >= 12) return 450;
  return 280;
}

function snapContextLength(raw: number): ContextLength {
  if (raw <= 8192) return 4096;
  if (raw <= 24576) return 16384;
  if (raw <= 65536) return 32768;
  return 131072;
}

export function App() {
  const [mode, setMode] = useState<AppMode>('checker');
  const [selectedModel, setSelectedModel] = useState<ModelSpec>(PRESET_MODELS[0]);
  const [selectedHardware, setSelectedHardware] = useState<HardwareProfile>(
    HARDWARE_DATABASE.find((h) => h.id === 'rtx-4090') ?? HARDWARE_DATABASE[0]
  );
  const [gpuCount, setGpuCount] = useState<number>(1);
  const [systemRamGb, setSystemRamGb] = useState<number>(32);

  const [isCustomMode, setIsCustomMode] = useState<boolean>(false);
  const [customVramGb, setCustomVramGb] = useState<number>(16);
  const [customBandwidthGbS, setCustomBandwidthGbS] = useState<number>(640);

  const [contextLength, setContextLength] = useState<ContextLength>(16384);
  const [kvDtype, setKvDtype] = useState<KvCacheDtype>('FP16');
  const [userQuantId, setUserQuantId] = useState<QuantId | null>(null);
  const [cliModalOpen, setCliModalOpen] = useState<boolean>(false);
  const [guideModalOpen, setGuideModalOpen] = useState<boolean>(false);

  // Hydrate initial state from URL query params (?model=...&vram=...&ram=...&bw=...&context=...&mode=...)
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);

    const modeParam = params.get('mode')?.toLowerCase();
    if (modeParam === 'reverse' || modeParam === 'recommend') {
      setMode('reverse');
    } else if (modeParam === 'finetune' || modeParam === 'lora' || modeParam === 'qlora') {
      setMode('finetune');
    } else if (modeParam === 'cluster' || modeParam === 'multigpu') {
      setMode('cluster');
    } else if (modeParam === 'benchmarks' || modeParam === 'bench') {
      setMode('benchmarks');
    }

    const gpuParam = params.get('gpu')?.toLowerCase();
    if (gpuParam) {
      const matchedHw = HARDWARE_DATABASE.find(
        (h) => h.id.toLowerCase() === gpuParam || h.name.toLowerCase().includes(gpuParam)
      );
      if (matchedHw) {
        setSelectedHardware(matchedHw);
        setIsCustomMode(false);
      }
    }

    const vramRaw = params.get('vram');
    const vramParam = vramRaw !== null ? Number(vramRaw) : Number.NaN;
    if (Number.isFinite(vramParam) && vramParam >= 0) {
      setIsCustomMode(true);
      setCustomVramGb(Math.min(192, Math.max(0, Math.round(vramParam))));
      const bwParam = Number(params.get('bw') ?? params.get('bandwidth'));
      if (Number.isFinite(bwParam) && bwParam >= 50) {
        setCustomBandwidthGbS(Math.min(3400, Math.max(100, Math.round(bwParam))));
      } else {
        setCustomBandwidthGbS(vramParam === 0 ? 100 : guessBandwidthFromVram(vramParam));
      }
    }

    const ramParam = Number(params.get('ram'));
    if (Number.isFinite(ramParam) && ramParam >= 4) {
      setSystemRamGb(Math.min(256, Math.max(8, Math.round(ramParam / 8) * 8 || 8)));
    }

    const ctxParam = Number(params.get('context'));
    if (Number.isFinite(ctxParam) && ctxParam > 0) {
      setContextLength(snapContextLength(ctxParam));
    }

    const modelParam = params.get('model')?.trim();
    if (modelParam) {
      const lower = modelParam.toLowerCase();
      const preset = PRESET_MODELS.find(
        (m) =>
          m.repoId.toLowerCase() === lower ||
          m.id.toLowerCase() === lower ||
          m.name.toLowerCase() === lower
      );
      if (preset) {
        setSelectedModel(preset);
      } else if (modelParam.includes('/')) {
        fetchHuggingFaceModel(modelParam)
          .then((liveModel) => setSelectedModel(liveModel))
          .catch(() => {
            // Silently fall back to default preset if repo is unreachable or gated
          });
      }
    }
  }, []);

  const effectiveHardware: HardwareProfile = useMemo(() => {
    if (!isCustomMode) return selectedHardware;
    return {
      id: 'custom-gpu',
      name: `Custom GPU (${customVramGb}GB)`,
      vendor: 'Custom',
      category: 'Custom',
      vramGb: customVramGb,
      bandwidthGbS: customBandwidthGbS,
      unifiedMemory: false,
      arch: 'Custom',
    };
  }, [isCustomMode, selectedHardware, customVramGb, customBandwidthGbS]);

  const results = useMemo(
    () =>
      calculateFitMatrix({
        model: selectedModel,
        hardware: effectiveHardware,
        gpuCount: isCustomMode ? 1 : gpuCount,
        systemRamGb,
        contextLength,
        kvDtype,
      }),
    [selectedModel, effectiveHardware, isCustomMode, gpuCount, systemRamGb, contextLength, kvDtype]
  );

  const recommended = useMemo(() => getRecommendedQuant(results), [results]);
  const activeQuantId: QuantId = userQuantId ?? recommended.quant.id;
  const activeQuantCalc =
    results.find((r) => r.quant.id === activeQuantId) ?? recommended;

  const handleInspectFromReverse = (model: ModelSpec, quantId: QuantId) => {
    setSelectedModel(model);
    setUserQuantId(quantId);
    setMode('checker');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="cosmic-mesh relative min-h-screen overflow-hidden">
      {/* Ambient Floating Orbs */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        <div className="animate-float-slow absolute -left-24 top-20 h-96 w-96 rounded-full bg-violet-600/20 blur-[120px]" />
        <div className="animate-float-delayed absolute -right-24 top-40 h-96 w-96 rounded-full bg-amber-500/15 blur-[130px]" />
        <div className="animate-pulse-soft absolute bottom-0 left-1/3 h-80 w-80 rounded-full bg-fuchsia-600/15 blur-[120px]" />
      </div>

      <Header
        mode={mode}
        onChangeMode={setMode}
        onOpenCliModal={() => setCliModalOpen(true)}
        onOpenGuideModal={() => setGuideModalOpen(true)}
        gpuCountInDb={HARDWARE_DATABASE.length}
        presetModelCount={PRESET_MODELS.length}
      />

      <main className="relative z-10 mx-auto max-w-7xl space-y-6 px-4 py-7 sm:px-6 lg:px-8">
        {mode === 'reverse' ? (
          <ReverseSearch
            selectedHardware={selectedHardware}
            effectiveHardware={effectiveHardware}
            onSelectHardware={(hw) => {
              setSelectedHardware(hw);
              setUserQuantId(null);
            }}
            gpuCount={gpuCount}
            onChangeGpuCount={setGpuCount}
            systemRamGb={systemRamGb}
            onChangeSystemRamGb={setSystemRamGb}
            isCustomMode={isCustomMode}
            onToggleCustomMode={setIsCustomMode}
            customVramGb={customVramGb}
            onChangeCustomVramGb={setCustomVramGb}
            customBandwidthGbS={customBandwidthGbS}
            onChangeCustomBandwidthGbS={setCustomBandwidthGbS}
            contextLength={contextLength}
            onChangeContextLength={setContextLength}
            kvDtype={kvDtype}
            onChangeKvDtype={setKvDtype}
            onInspectModel={handleInspectFromReverse}
          />
        ) : mode === 'finetune' ? (
          <FineTuneCalculator
            selectedModel={selectedModel}
            onSelectModel={(m) => {
              setSelectedModel(m);
              setUserQuantId(null);
            }}
            effectiveHardware={effectiveHardware}
            gpuCount={isCustomMode ? 1 : gpuCount}
            onSelectHardware={(hw) => {
              setSelectedHardware(hw);
              setIsCustomMode(false);
            }}
          />
        ) : mode === 'cluster' ? (
          <ClusterPlanner
            initialModel={selectedModel}
            initialHardware={effectiveHardware}
          />
        ) : mode === 'benchmarks' ? (
          <BenchmarksView />
        ) : (
          <>
            {/* Hero Verdict Banner */}
            <div className="glass-card overflow-hidden rounded-3xl p-5 sm:p-6">
              <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
                <div className="space-y-1.5">
                  <div className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-[11px] font-medium text-violet-200">
                    <Sparkles className="h-3.5 w-3.5 text-amber-300" />
                    <span>Instant Compatibility Verdict</span>
                  </div>
                  <h2 className="text-xl font-bold tracking-tight text-white sm:text-2xl">
                    {selectedModel.name}{' '}
                    <span className="font-normal text-slate-400">on</span>{' '}
                    <span className="bg-gradient-to-r from-violet-300 to-amber-200 bg-clip-text text-transparent">
                      {!isCustomMode && gpuCount > 1 && !effectiveHardware.unifiedMemory
                        ? `${gpuCount}× ${effectiveHardware.name}`
                        : effectiveHardware.name}
                    </span>
                  </h2>
                  <p className="text-xs text-slate-300 sm:text-sm">
                    Best fit:{' '}
                    <strong className="font-mono text-white">{recommended.quant.id}</strong> —{' '}
                    {recommended.statusDetail}
                    {recommended.estTokensPerSec > 0 && recommended.verdict !== 'OFFLOAD' && (
                      <>
                        {' '}
                        at{' '}
                        <strong className="font-mono text-amber-300">
                          ~{recommended.estTokensPerSec.toFixed(1)} tok/s
                        </strong>
                      </>
                    )}
                  </p>
                </div>

                <div className="grid grid-cols-3 gap-2.5 sm:gap-3">
                  <div className="glass-subcard rounded-2xl px-3.5 py-2.5 text-center">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      Best Quant
                    </div>
                    <div className="mt-0.5 font-mono text-base font-bold text-white">
                      {recommended.quant.id}
                    </div>
                  </div>
                  <div className="glass-subcard rounded-2xl px-3.5 py-2.5 text-center">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      GPU Layers
                    </div>
                    <div className="mt-0.5 font-mono text-base font-bold text-violet-200">
                      {recommended.verdict === 'NO_FIT'
                        ? 'OOM'
                        : `${recommended.gpuLayers}/${recommended.totalLayers}`}
                    </div>
                  </div>
                  <div className="glass-subcard rounded-2xl px-3.5 py-2.5 text-center">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      Est. Speed
                    </div>
                    <div className="mt-0.5 font-mono text-base font-bold text-amber-200">
                      {recommended.estTokensPerSec > 0
                        ? `${recommended.estTokensPerSec.toFixed(0)} t/s`
                        : 'OOM'}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Two-Column Input Grid */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <ModelSelector
                selectedModel={selectedModel}
                onSelectModel={(m) => {
                  setSelectedModel(m);
                  setUserQuantId(null);
                }}
              />
              <HardwareSelector
                selectedHardware={selectedHardware}
                onSelectHardware={(hw) => {
                  setSelectedHardware(hw);
                  setUserQuantId(null);
                }}
                gpuCount={gpuCount}
                onChangeGpuCount={setGpuCount}
                systemRamGb={systemRamGb}
                onChangeSystemRamGb={setSystemRamGb}
                isCustomMode={isCustomMode}
                onToggleCustomMode={setIsCustomMode}
                customVramGb={customVramGb}
                onChangeCustomVramGb={setCustomVramGb}
                customBandwidthGbS={customBandwidthGbS}
                onChangeCustomBandwidthGbS={setCustomBandwidthGbS}
              />
            </div>

            {/* Full-Width Fit Matrix */}
            <FitMatrix
              model={selectedModel}
              results={results}
              selectedQuantId={activeQuantId}
              onSelectQuantId={setUserQuantId}
              contextLength={contextLength}
              onChangeContextLength={setContextLength}
              kvDtype={kvDtype}
              onChangeKvDtype={setKvDtype}
            />

            {/* Full-Width 1-Click Run Commands */}
            <RunCommands
              model={selectedModel}
              selectedQuant={activeQuantCalc}
              contextLength={contextLength}
              gpuCount={isCustomMode || effectiveHardware.unifiedMemory ? 1 : gpuCount}
            />
          </>
        )}

        <footer className="flex flex-wrap items-center justify-between gap-2 pb-6 pt-2 text-xs text-slate-500">
          <span className="flex items-center gap-1.5">
            <Cpu className="h-3.5 w-3.5 text-violet-400" />
            ModelFit v0.3.0 • Open-Source MIT • Inference, LoRA/QLoRA, Multi-GPU &amp; Benchmarks
          </span>
          <span className="flex items-center gap-1.5">
            <Layers className="h-3.5 w-3.5 text-amber-400" />
            Live config.json fetched directly from huggingface.co
          </span>
        </footer>
      </main>

      {/* Plain-English Beginner Guide Modal */}
      <BeginnerGuideModal open={guideModalOpen} onClose={() => setGuideModalOpen(false)} />

      {/* CLI Companion Modal */}
      {cliModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-md"
          onClick={() => setCliModalOpen(false)}
        >
          <div
            className="glass-card w-full max-w-xl rounded-3xl p-6"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-400/30 bg-amber-500/20">
                  <Terminal className="h-4 w-4 text-amber-200" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-white">ModelFit CLI Companion v0.3</h3>
                  <p className="text-xs text-slate-400">
                    Auto-detects your local GPU, runs local benchmarks &amp; recommends LLMs
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setCliModalOpen(false)}
                className="rounded-xl p-1.5 text-slate-400 hover:bg-white/10 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3 text-xs text-slate-300">
              <p>
                Run the zero-dependency Python CLI from{' '}
                <code className="text-violet-300">cli/modelfit_cli.py</code> on Windows, macOS
                (Apple Silicon), or Linux:
              </p>
              <pre className="overflow-x-auto rounded-2xl border border-white/15 bg-black/60 p-4 font-mono text-[11px] leading-relaxed text-amber-100">
{`# NEW in v0.3.0: Run local memory-bandwidth & token throughput benchmark
python cli/modelfit_cli.py bench

# Reverse Search: Recommend the best models for THIS PC
python cli/modelfit_cli.py recommend --category coding --context 8192

# Auto-detect local GPU/VRAM/RAM and test any Hugging Face model
python cli/modelfit_cli.py Qwen/Qwen2.5-7B-Instruct

# Open the ModelFit web UI pre-filled with your local hardware
python cli/modelfit_cli.py deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --open

# Or install globally as the 'modelfit' command
pip install -e ./cli
modelfit bench`}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
