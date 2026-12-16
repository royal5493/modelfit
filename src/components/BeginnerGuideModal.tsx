import React from 'react';
import {
  BookOpen,
  Cpu,
  Gauge,
  HelpCircle,
  Layers,
  MemoryStick,
  Sparkles,
  X,
} from 'lucide-react';

interface BeginnerGuideModalProps {
  open: boolean;
  onClose: () => void;
}

export const BeginnerGuideModal: React.FC<BeginnerGuideModalProps> = ({ open, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-md"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-labelledby="beginner-guide-title"
    >
      <div
        className="glass-card max-h-[88vh] w-full max-w-2xl overflow-y-auto rounded-3xl p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-5 flex items-center justify-between gap-3 border-b border-white/10 pb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl border border-emerald-400/35 bg-emerald-500/20">
              <BookOpen className="h-5 w-5 text-emerald-200" />
            </div>
            <div>
              <h3 id="beginner-guide-title" className="text-base font-bold text-white sm:text-lg">
                Plain-English Guide: What Do These Terms Mean?
              </h3>
              <p className="text-xs text-slate-400">
                New to AI &amp; PC hardware? Here is everything explained in 60 seconds — zero jargon.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Beginner Guide"
            className="rounded-xl p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 text-xs leading-relaxed text-slate-200 sm:text-[13px]">
          {/* 1. How to find your GPU */}
          <div className="rounded-2xl border border-amber-400/30 bg-amber-500/10 p-4">
            <div className="mb-2 flex items-center gap-2 font-bold text-amber-200">
              <HelpCircle className="h-4 w-4 shrink-0" />
              <span>How to Find Your GPU in 5 Seconds</span>
            </div>
            <ul className="space-y-1.5 text-slate-200">
              <li>
                <strong className="text-white">Windows:</strong> Press{' '}
                <kbd className="rounded bg-black/50 px-1.5 py-0.5 font-mono text-[11px] text-amber-200">
                  Ctrl + Shift + Esc
                </kbd>{' '}
                → click <strong>Performance</strong> → click <strong>GPU</strong>. Your GPU name is at
                the top-right, and <strong>Dedicated GPU memory</strong> is your VRAM.
              </li>
              <li>
                <strong className="text-white">Mac:</strong> Click the{' '}
                <strong className="text-white">Apple menu ()</strong> (top-left) →{' '}
                <strong>About This Mac</strong>. Look for <strong>Chip</strong> (e.g. Apple M3) and{' '}
                <strong>Memory</strong> (e.g. 16 GB or 24 GB).
              </li>
              <li>
                <strong className="text-white">No dedicated GPU?</strong> That&apos;s totally fine!
                Switch to <strong>Custom → 0 GB VRAM</strong> and set your System RAM — ModelFit
                will show which lightweight models still run on your CPU.
              </li>
            </ul>
          </div>

          {/* 2. Glossary Grid */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="glass-subcard rounded-2xl p-3.5">
              <div className="mb-1.5 flex items-center gap-1.5 font-bold text-violet-200">
                <MemoryStick className="h-4 w-4 shrink-0" />
                <span>VRAM vs. System RAM</span>
              </div>
              <p className="text-slate-300">
                Think of <strong className="text-white">VRAM</strong> (GPU memory) as a super-fast
                desk right in front of the AI, and <strong className="text-white">System RAM</strong>{' '}
                as a bigger filing cabinet across the room. Fitting the whole AI in VRAM makes it{' '}
                <strong className="text-emerald-300">5–15× faster</strong>. On Apple Silicon Macs,
                both share one fast Unified Memory pool!
              </p>
            </div>

            <div className="glass-subcard rounded-2xl p-3.5">
              <div className="mb-1.5 flex items-center gap-1.5 font-bold text-amber-200">
                <Sparkles className="h-4 w-4 shrink-0" />
                <span>What is Q4_K_M vs. FP16?</span>
              </div>
              <p className="text-slate-300">
                <strong className="text-white">FP16</strong> is the huge, uncompressed original AI
                file. <strong className="text-amber-200">Q4_K_M</strong> is a smaller compressed
                version (~70% smaller) that runs <strong className="text-white">3× faster</strong>{' '}
                with almost identical quality — just like how a high-quality MP3 sounds like a CD.
                It&apos;s the #1 choice for home PCs.
              </p>
            </div>

            <div className="glass-subcard rounded-2xl p-3.5">
              <div className="mb-1.5 flex items-center gap-1.5 font-bold text-emerald-200">
                <Gauge className="h-4 w-4 shrink-0" />
                <span>What is tok/s (Tokens per Second)?</span>
              </div>
              <p className="text-slate-300">
                1 token ≈ ¾ of a word.{' '}
                <strong className="text-emerald-300">15+ tok/s</strong> is faster than human reading
                speed! <strong className="text-white">40+ tok/s</strong> feels instant. Under{' '}
                <strong className="text-amber-300">5 tok/s</strong> feels slow, like watching
                someone type word-by-word.
              </p>
            </div>

            <div className="glass-subcard rounded-2xl p-3.5">
              <div className="mb-1.5 flex items-center gap-1.5 font-bold text-sky-200">
                <Layers className="h-4 w-4 shrink-0" />
                <span>Context Length &amp; KV-Cache</span>
              </div>
              <p className="text-slate-300">
                <strong className="text-white">Context</strong> is how much conversation or code the
                AI can remember at once (4K ≈ 6 pages, 32K ≈ 50 pages).{' '}
                <strong className="text-white">KV-Cache</strong> is the extra memory reserved to
                hold that conversation — longer chats need more VRAM.
              </p>
            </div>
          </div>

          {/* 3. LoRA & Color Guide */}
          <div className="glass-subcard rounded-2xl p-3.5">
            <div className="mb-1.5 flex items-center gap-1.5 font-bold text-fuchsia-200">
              <Cpu className="h-4 w-4 shrink-0" />
              <span>What is LoRA / QLoRA &amp; What Do the Colors Mean?</span>
            </div>
            <p className="text-slate-300">
              <strong className="text-white">LoRA / QLoRA</strong> lets you teach an AI your own
              style or data by attaching a tiny adapter (~1% of the model&apos;s size) instead of
              retraining the whole brain.
            </p>
            <div className="mt-2.5 flex flex-wrap gap-2 text-[11px]">
              <span className="rounded-full border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-0.5 font-semibold text-emerald-200">
                Green = Fits 100% on GPU (Fast!)
              </span>
              <span className="rounded-full border border-amber-400/40 bg-amber-500/15 px-2.5 py-0.5 font-semibold text-amber-200">
                Yellow = Tight Fit or Hybrid GPU+RAM
              </span>
              <span className="rounded-full border border-rose-400/40 bg-rose-500/15 px-2.5 py-0.5 font-semibold text-rose-200">
                Red = Too Big (Pick a smaller model)
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
