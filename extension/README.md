# ModelFit Chrome / Edge Extension (Manifest V3)

Injects a live Apple Liquid Glass **"Will It Run on My PC?"** pill badge directly next to the model title on every `https://huggingface.co/<org>/<model>` page — e.g.:

> `⚡ Fits RTX 5050 Laptop · Q4_K_M (5.9 GB · ~58 tok/s)`

Clicking the badge opens the full **ModelFit Web UI** pre-filled with that model and your saved GPU/VRAM/RAM specs.

---

## 30-Second Install ("Load Unpacked")

1. Open **`chrome://extensions`** in Google Chrome (or **`edge://extensions`** in Microsoft Edge).
2. Enable **Developer mode** using the toggle in the top-right corner.
3. Click **Load unpacked** and select this `extension/` folder.
4. Click the **ModelFit** icon in your browser toolbar, pick your GPU preset (or enter custom VRAM/RAM), and click **Save & Update HF Badges**.
5. Visit any model on Hugging Face (for example, `https://huggingface.co/Qwen/Qwen2.5-7B-Instruct`) — your live compatibility badge appears automatically!

## Features

- **SPA-Aware Navigation:** Uses `MutationObserver` + `popstate` listeners so badges update seamlessly as you click between models on Hugging Face.
- **Live `config.json` Inspection:** Computes GQA/MLA KV-Cache and MoE active parameters directly from each repo's `config.json`.
- **Instant Sync:** Updating your GPU in the toolbar popup immediately refreshes badges on open Hugging Face tabs via `chrome.storage.sync`.
