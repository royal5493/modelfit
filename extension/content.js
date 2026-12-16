(() => {
  'use strict';

  const DEFAULT_PROFILE = {
    gpuName: 'RTX 4090',
    vramGb: 24,
    ramGb: 32,
    bandwidthGbS: 1008,
    unifiedMemory: false,
    webUrl: 'http://localhost:5173',
  };

  const QUANTS = [
    { id: 'FP16', bpw: 16.0 },
    { id: 'Q8_0', bpw: 8.5 },
    { id: 'Q6_K', bpw: 6.56 },
    { id: 'Q4_K_M', bpw: 4.85 },
    { id: 'Q3_K_M', bpw: 3.89 },
  ];

  const IGNORED_PREFIXES = new Set([
    'datasets',
    'spaces',
    'docs',
    'blog',
    'models',
    'tasks',
    'settings',
    'organizations',
    'pricing',
    'enterprise',
    'chat',
    'papers',
    'collections',
    'posts',
    'login',
    'join',
    'logout',
    'api',
    'new',
    'new-dataset',
    'new-space',
    'new-organization',
    'hardware',
    'endpoints',
    'inference-endpoints',
    'inference-providers',
    'hub',
    'learn',
    'course',
    'support',
    'security',
    'terms-of-service',
    'privacy',
    'brand',
    'careers',
    'subscribe',
    'oauth',
    'avatars',
    'front',
    'resolve',
  ]);

  const RESERVED_SECOND_SEGMENTS = new Set([
    'settings',
    'collections',
    'activity',
    'likes',
    'following',
    'followers',
    'upvotes',
    'papers',
    'posts',
    'spaces',
    'datasets',
    'models',
    'notifications',
    'billing',
  ]);

  const VALID_MODEL_SUBROUTES = new Set([
    'tree',
    'blob',
    'discussions',
    'community',
    'commit',
    'commits',
    'raw',
    'resolve',
  ]);

  const BYTES_PER_GIB = 1024 ** 3;
  const configCache = new Map();
  let lastRenderedUrl = '';
  let cachedProfile = { ...DEFAULT_PROFILE };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function extractRepoId(pathname) {
    const cleanPath = String(pathname || '').split('?')[0].split('#')[0];
    const parts = cleanPath.split('/').filter(Boolean);
    if (parts.length < 2) return null;
    if (IGNORED_PREFIXES.has(parts[0].toLowerCase())) return null;
    if (RESERVED_SECOND_SEGMENTS.has(parts[1].toLowerCase())) return null;
    // If there is a 3rd segment (e.g. /owner/repo/tree/main), only allow known model repo subroutes
    if (parts.length >= 3 && !VALID_MODEL_SUBROUTES.has(parts[2].toLowerCase())) {
      return null;
    }
    return `${parts[0]}/${parts[1]}`;
  }

  function estimateModelFromConfig(raw) {
    const cfg =
      raw && typeof raw.text_config === 'object' && raw.text_config
        ? { ...raw, ...raw.text_config }
        : raw;

    if (!cfg || !cfg.hidden_size || !cfg.num_hidden_layers) {
      return null;
    }

    const h = Number(cfg.hidden_size);
    const L = Number(cfg.num_hidden_layers);
    const nHeads = Number(cfg.num_attention_heads || 32);
    const nKv = Number(cfg.num_key_value_heads || nHeads);
    const headDim = Number(cfg.head_dim || Math.round(h / Math.max(1, nHeads)));
    const V = Number(cfg.vocab_size || 32000);
    const inter = Number(cfg.intermediate_size || h * 4);
    const moeInter = Number(cfg.moe_intermediate_size || inter);

    const nExperts = Number(
      cfg.num_local_experts || cfg.n_routed_experts || cfg.num_experts || 1
    );
    const kExperts = Number(cfg.num_experts_per_tok || (nExperts > 1 ? 2 : 1));
    const nShared = Number(cfg.n_shared_experts || 0);
    const tieEmb = Boolean(cfg.tie_word_embeddings);

    const embParams = V * h * (tieEmb ? 1 : 2);
    const attnLayer = 2 * h * (nHeads * headDim) + 2 * h * (nKv * headDim);

    let totalMlp;
    let activeMlp;
    if (nExperts > 1) {
      const expP = 3 * h * moeInter;
      const routerP = h * nExperts;
      const sharedP = nShared * 3 * h * moeInter;
      totalMlp = nExperts * expP + routerP + sharedP;
      activeMlp = kExperts * expP + routerP + sharedP;
    } else {
      totalMlp = 3 * h * inter;
      activeMlp = totalMlp;
    }

    const normParams = (2 * L + 1) * h;
    const totalParamsB = (embParams + L * (attnLayer + totalMlp) + normParams) / 1e9;
    const activeParamsB = (embParams + L * (attnLayer + activeMlp) + normParams) / 1e9;

    return {
      totalParamsB,
      activeParamsB,
      numHiddenLayers: L,
      numKeyValueHeads: nKv,
      headDim,
      kvLoraRank: cfg.kv_lora_rank ? Number(cfg.kv_lora_rank) : 0,
      qkRopeHeadDim: cfg.qk_rope_head_dim ? Number(cfg.qk_rope_head_dim) : 64,
    };
  }

  function evaluateFit(model, profile, contextLength = 8192) {
    const safeVram = Number.isFinite(Number(profile.vramGb)) ? Math.max(0, Number(profile.vramGb)) : 0;
    const safeRam = Number.isFinite(Number(profile.ramGb)) ? Math.max(0, Number(profile.ramGb)) : 16;
    const safeBw = Number.isFinite(Number(profile.bandwidthGbS)) ? Math.max(0, Number(profile.bandwidthGbS)) : 60;
    const safeCtx = Number.isFinite(Number(contextLength)) && Number(contextLength) > 0 ? Number(contextLength) : 8192;

    const usableRatio = profile.unifiedMemory ? 0.75 : 0.96;
    const usableVram = safeVram * usableRatio;
    const usableRam = profile.unifiedMemory ? 0 : safeRam * 0.72;
    const effGpuBw = safeBw * (profile.unifiedMemory ? 0.74 : 0.7);
    const effRamBw = 60 * 0.62;

    const kvBytes =
      model.kvLoraRank > 0
        ? model.numHiddenLayers * (model.kvLoraRank + model.qkRopeHeadDim) * safeCtx * 2
        : 2 * model.numHiddenLayers * model.numKeyValueHeads * model.headDim * safeCtx * 2;
    const kvGb = kvBytes / BYTES_PER_GIB;

    const rows = QUANTS.map((q) => {
      const weightsGb = (model.totalParamsB * 1e9 * q.bpw) / 8 / BYTES_PER_GIB;
      const overheadGb = 0.5 + Math.min(2.4, 0.045 * weightsGb + (safeCtx / 131072) * 0.45);
      const totalGb = weightsGb + kvGb + overheadGb;

      const activeWeightGb = (model.activeParamsB * 1e9 * q.bpw) / 8 / BYTES_PER_GIB;
      const activeReadGb = activeWeightGb + kvGb * 0.35;

      let verdict = 'NO_FIT';
      let tokS = 0;

      if (usableVram > 0 && totalGb <= usableVram * 0.9) {
        verdict = 'FIT';
        tokS = effGpuBw / Math.max(0.05, activeReadGb);
      } else if (usableVram > 0 && totalGb <= usableVram) {
        verdict = 'TIGHT';
        tokS = (effGpuBw / Math.max(0.05, activeReadGb)) * 0.94;
      } else if (!profile.unifiedMemory && totalGb <= usableVram + usableRam) {
        verdict = 'OFFLOAD';
        const gpuFrac = Math.max(0, Math.min(0.95, (usableVram - overheadGb) / Math.max(0.1, weightsGb + kvGb)));
        const ramFrac = 1 - gpuFrac;
        const t =
          (activeReadGb * gpuFrac) / Math.max(1, effGpuBw) +
          (activeReadGb * ramFrac) / Math.max(1, effRamBw) +
          (gpuFrac > 0 ? 0.004 : 0);
        tokS = 1 / Math.max(0.001, t);
      }

      return {
        quant: q.id,
        totalGb,
        verdict,
        tokS: Math.min(380, tokS),
      };
    });

    return (
      rows.find((r) => r.verdict === 'FIT') ||
      rows.find((r) => r.verdict === 'TIGHT') ||
      rows.find((r) => r.verdict === 'OFFLOAD' && r.quant === 'Q4_K_M') ||
      rows.find((r) => r.verdict === 'OFFLOAD') ||
      rows.find((r) => r.quant === 'Q4_K_M') ||
      rows[0]
    );
  }

  function buildModelFitUrl(repoId, profile) {
    const base = (profile.webUrl || DEFAULT_PROFILE.webUrl).replace(/\/+$/, '');
    const params = new URLSearchParams({
      model: repoId,
      vram: String(profile.vramGb),
      ram: String(profile.ramGb),
      bw: String(profile.bandwidthGbS),
      context: '8192',
    });
    return `${base}/?${params.toString()}`;
  }

  function findHeaderAnchor() {
    const h1 = document.querySelector('header h1') || document.querySelector('main h1') || document.querySelector('h1');
    return h1;
  }

  function renderBadge(repoId, state) {
    const anchor = findHeaderAnchor();
    if (!anchor) return;

    let wrap = document.getElementById('modelfit-hf-badge');
    if (!wrap) {
      wrap = document.createElement('span');
      wrap.id = 'modelfit-hf-badge';
      wrap.className = 'modelfit-badge-wrap';
      anchor.appendChild(wrap);
    }

    const href = buildModelFitUrl(repoId, cachedProfile);

    if (state.loading) {
      wrap.innerHTML = `<a class="modelfit-badge modelfit-badge--loading" href="${href}" target="_blank" rel="noreferrer">⚡ Checking ModelFit…</a>`;
      return;
    }

    const best = state.best;
    const safeGpuName = escapeHtml(cachedProfile.gpuName || 'Your GPU');
    let cls = 'modelfit-badge--oom';
    let prefix = `OOM on ${safeGpuName}`;
    if (best.verdict === 'FIT') {
      cls = 'modelfit-badge--fit';
      prefix = `⚡ Fits ${safeGpuName}`;
    } else if (best.verdict === 'TIGHT') {
      cls = 'modelfit-badge--tight';
      prefix = `⚡ Tight on ${safeGpuName}`;
    } else if (best.verdict === 'OFFLOAD') {
      cls = 'modelfit-badge--offload';
      prefix = `⚡ Hybrid ${safeGpuName}`;
    }

    const speedPart = best.tokS > 0 ? ` · ~${Math.round(best.tokS)} tok/s` : '';
    wrap.innerHTML = `
      <a class="modelfit-badge ${cls}" href="${escapeHtml(href)}" target="_blank" rel="noreferrer" title="Open full VRAM breakdown & run commands in ModelFit">
        <span class="modelfit-badge__dot"></span>
        <span>${prefix} · <span class="modelfit-badge__quant">${escapeHtml(best.quant)}</span></span>
        <span class="modelfit-badge__meta">(${best.totalGb.toFixed(1)} GB${speedPart})</span>
      </a>
    `;
  }

  async function inspectCurrentPage(force = false) {
    const repoId = extractRepoId(window.location.pathname);
    if (!repoId) {
      const existing = document.getElementById('modelfit-hf-badge');
      if (existing) existing.remove();
      return;
    }

    const pageKey = `${repoId}|${cachedProfile.gpuName}|${cachedProfile.vramGb}|${cachedProfile.ramGb}`;
    if (!force && lastRenderedUrl === pageKey && document.getElementById('modelfit-hf-badge')) {
      return;
    }
    lastRenderedUrl = pageKey;

    let model = configCache.get(repoId);
    if (model === undefined) {
      renderBadge(repoId, { loading: true });
      try {
        const res = await fetch(`https://huggingface.co/${repoId}/resolve/main/config.json`, {
          credentials: 'omit',
        });
        if (!res.ok) {
          configCache.set(repoId, null);
          const existing = document.getElementById('modelfit-hf-badge');
          if (existing) existing.remove();
          return;
        }
        const json = await res.json();
        model = estimateModelFromConfig(json);
        configCache.set(repoId, model);
      } catch {
        configCache.set(repoId, null);
        const existing = document.getElementById('modelfit-hf-badge');
        if (existing) existing.remove();
        return;
      }
    }

    if (!model) {
      const existing = document.getElementById('modelfit-hf-badge');
      if (existing) existing.remove();
      return;
    }

    const best = evaluateFit(model, cachedProfile, 8192);
    renderBadge(repoId, { loading: false, best });
  }

  function loadProfileAndRun() {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.sync) {
      chrome.storage.sync.get(DEFAULT_PROFILE, (items) => {
        cachedProfile = { ...DEFAULT_PROFILE, ...items };
        inspectCurrentPage(true);
      });

      chrome.storage.onChanged.addListener((changes, area) => {
        if (area !== 'sync') return;
        for (const [k, v] of Object.entries(changes)) {
          cachedProfile[k] = v.newValue;
        }
        inspectCurrentPage(true);
      });
    } else {
      inspectCurrentPage(true);
    }
  }

  // Handle Hugging Face SPA client-side navigation via MutationObserver + popstate
  let debounceTimer = null;
  const observer = new MutationObserver(() => {
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => inspectCurrentPage(false), 350);
  });

  observer.observe(document.documentElement, { childList: true, subtree: true });
  window.addEventListener('popstate', () => inspectCurrentPage(true));

  loadProfileAndRun();
})();
