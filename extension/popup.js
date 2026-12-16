const GPU_PRESETS = [
  { id: 'rtx-5090', name: 'RTX 5090', vramGb: 32, bandwidthGbS: 1792, unifiedMemory: false },
  { id: 'rtx-5080', name: 'RTX 5080', vramGb: 16, bandwidthGbS: 960, unifiedMemory: false },
  { id: 'rtx-5070-ti', name: 'RTX 5070 Ti', vramGb: 16, bandwidthGbS: 896, unifiedMemory: false },
  { id: 'rtx-5060-ti-16', name: 'RTX 5060 Ti 16GB', vramGb: 16, bandwidthGbS: 448, unifiedMemory: false },
  { id: 'rtx-5050-laptop', name: 'RTX 5050 Laptop', vramGb: 8, bandwidthGbS: 384, unifiedMemory: false },
  { id: 'rtx-4090', name: 'RTX 4090', vramGb: 24, bandwidthGbS: 1008, unifiedMemory: false },
  { id: 'rtx-4080-super', name: 'RTX 4080 Super', vramGb: 16, bandwidthGbS: 736, unifiedMemory: false },
  { id: 'rtx-4070-ti-super', name: 'RTX 4070 Ti Super', vramGb: 16, bandwidthGbS: 672, unifiedMemory: false },
  { id: 'rtx-4060', name: 'RTX 4060', vramGb: 8, bandwidthGbS: 272, unifiedMemory: false },
  { id: 'rtx-3090', name: 'RTX 3090', vramGb: 24, bandwidthGbS: 936, unifiedMemory: false },
  { id: 'rtx-3060-12', name: 'RTX 3060 12GB', vramGb: 12, bandwidthGbS: 360, unifiedMemory: false },
  { id: 'rx-7900-xtx', name: 'RX 7900 XTX', vramGb: 24, bandwidthGbS: 960, unifiedMemory: false },
  { id: 'm4-max-128', name: 'Apple M4 Max 128GB', vramGb: 128, bandwidthGbS: 546, unifiedMemory: true },
  { id: 'm4-pro-48', name: 'Apple M4 Pro 48GB', vramGb: 48, bandwidthGbS: 273, unifiedMemory: true },
  { id: 'm3-ultra-192', name: 'Apple M3 Ultra 192GB', vramGb: 192, bandwidthGbS: 819, unifiedMemory: true },
  { id: 'm3-max-64', name: 'Apple M3 Max 64GB', vramGb: 64, bandwidthGbS: 400, unifiedMemory: true },
  { id: 'm2-ultra-192', name: 'Apple M2 Ultra 192GB', vramGb: 192, bandwidthGbS: 800, unifiedMemory: true },
  { id: 'custom', name: 'Custom GPU...', vramGb: 16, bandwidthGbS: 500, unifiedMemory: false },
];

const DEFAULT_PROFILE = {
  gpuPreset: 'rtx-4090',
  gpuName: 'RTX 4090',
  vramGb: 24,
  ramGb: 32,
  bandwidthGbS: 1008,
  unifiedMemory: false,
  webUrl: 'http://localhost:5173',
};

const els = {
  preset: document.getElementById('gpuPreset'),
  gpuName: document.getElementById('gpuName'),
  vramGb: document.getElementById('vramGb'),
  ramGb: document.getElementById('ramGb'),
  bandwidthGbS: document.getElementById('bandwidthGbS'),
  unifiedMemory: document.getElementById('unifiedMemory'),
  webUrl: document.getElementById('webUrl'),
  saveBtn: document.getElementById('saveBtn'),
  status: document.getElementById('status'),
};

for (const p of GPU_PRESETS) {
  const opt = document.createElement('option');
  opt.value = p.id;
  opt.textContent =
    p.id === 'custom'
      ? p.name
      : `${p.name} (${p.vramGb} GB · ${p.bandwidthGbS} GB/s)`;
  els.preset.appendChild(opt);
}

els.preset.addEventListener('change', () => {
  const match = GPU_PRESETS.find((p) => p.id === els.preset.value);
  if (!match || match.id === 'custom') return;
  els.gpuName.value = match.name;
  els.vramGb.value = String(match.vramGb);
  els.bandwidthGbS.value = String(match.bandwidthGbS);
  els.unifiedMemory.checked = match.unifiedMemory;
  if (match.unifiedMemory) {
    els.ramGb.value = String(match.vramGb);
  }
});

chrome.storage.sync.get(DEFAULT_PROFILE, (items) => {
  const data = { ...DEFAULT_PROFILE, ...items };
  els.preset.value = data.gpuPreset || 'custom';
  els.gpuName.value = data.gpuName;
  els.vramGb.value = String(data.vramGb);
  els.ramGb.value = String(data.ramGb);
  els.bandwidthGbS.value = String(data.bandwidthGbS);
  els.unifiedMemory.checked = Boolean(data.unifiedMemory);
  els.webUrl.value = data.webUrl || DEFAULT_PROFILE.webUrl;
});

els.saveBtn.addEventListener('click', () => {
  const payload = {
    gpuPreset: els.preset.value,
    gpuName: els.gpuName.value.trim() || 'My GPU',
    vramGb: Math.max(2, Number(els.vramGb.value) || 8),
    ramGb: Math.max(4, Number(els.ramGb.value) || 16),
    bandwidthGbS: Math.max(50, Number(els.bandwidthGbS.value) || 320),
    unifiedMemory: Boolean(els.unifiedMemory.checked),
    webUrl: els.webUrl.value.trim() || DEFAULT_PROFILE.webUrl,
  };

  chrome.storage.sync.set(payload, () => {
    els.status.textContent = `Saved ${payload.gpuName} (${payload.vramGb} GB) — badges refreshed!`;
    setTimeout(() => {
      els.status.textContent = '';
    }, 2400);
  });
});
