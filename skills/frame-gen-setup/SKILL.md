---
name: frame-gen-setup
description: >-
  Interactive first-run setup and environment diagnostic guide for Frame-Gen Studio.
  Use whenever a user asks to set up Frame-Gen Studio, when `doctor --json` reports
  missing Vulkan tools, ComfyUI/Wan 2.2 weights, or local `voice_cloner`, or when
  configuring a shared persistent `runtimeDir` on a high-capacity drive.
---

# Frame-Gen Studio — Agent Setup & Onboarding Guide

Follow this exact procedure whenever setting up Frame-Gen Studio on a new machine or adding optional capabilities (Wan 2.2 AI motion, local `voice_cloner` Chatterbox voices, or Gemini API key).

---

## Step 1 — Bootstrap `agy-node` & Run `doctor --json` (Zero Node / Zero Git Required!)

Users do **not** need global Node.js, pnpm, or Git installed to start:

- **Windows (PowerShell)**:
  ```powershell
  & "<plugin-root>/scripts/bootstrap-node.cmd" "<plugin-root>/scripts/ensure_engine.mjs" --workspace "<workspace>"
  agy-node "<resolved-workspace>/scripts/studio-cli.mjs" doctor --json
  ```
- **macOS / Linux**:
  ```sh
  sh "<plugin-root>/scripts/bootstrap-node.sh" "<plugin-root>/scripts/ensure_engine.mjs" --workspace "<workspace>"
  agy-node "<resolved-workspace>/scripts/studio-cli.mjs" doctor --json
  ```

*(Inside a full developer git checkout with `pnpm install`, `pnpm studio doctor --json` is equivalent.)*

Inspect the JSON output carefully:
- `hardware`: auto-detected GPU (`nvidia` CUDA / `amd` ROCm / `apple` MPS / `cpu`) and `vramGb`
- `systemRamGb` & `recommendLowVramMode`: automatically `true` when GPU VRAM `< 12 GB` or System RAM `< 24 GB` (routes to **Low-VRAM Mode — Wan 2.2 `TI2V-5B`**!)
- `disk.availableGb`: free disk space on the resolved `runtimeDir` drive
- `tooling`: `browserAvailable` (Edge/Chrome for WebCodecs MP4 export), `gitAvailable`, `uvAvailable`
- `vulkanTools`: `nihuiRifeInstalled`, `tntwiseRifeInstalled`, `realesrganInstalled`
- `videoGen`: `comfyInstalled`, `torchGpuReady`, and `models.{sharedReady, ti2v5bReady, i2vReady, t2vReady, s2vReady}`
- `voice`: `voiceClonerInstalled`, `geminiApiKeyConfigured`
- `tiers`: `liteReady`, `lowVram5bReady`, `standardI2vReady`, `fullCinemaReady`

---

## Step 2 — Ask the User Which Tier & Storage Drive to Use

If the user has not already specified a tier or storage location, use `ask_question` with clear sizes and hardware recommendations (when `recommendLowVramMode === true`, recommend **Low-VRAM Mode — Wan 2.2 `TI2V-5B`** first!):

| Install Tier | Min VRAM | Min RAM | Approx. Disk | Recommended Hardware | What It Unlocks |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Tier 1 — Lite** | `4 GB` *(or CPU)* | `8 GB` | `~300 MB` | Any Windows / macOS / Linux machine | Contact sheets & image sequences → Vulkan RIFE `60 FPS` → `2×` Real-ESRGAN → Themes/VFX/Audio → `1080p` WebCodecs MP4 (zero Python/ComfyUI!) |
| **Tier 1.5 — Low-VRAM AI Motion (`Wan 2.2 TI2V-5B`)** | **`6–8 GB`** | **`16 GB`** | **`~18 GB`** | `6–11 GB` VRAM laptops/desktops (RTX 3060/4060/4070 8–12 GB, RX 6600/7600, Apple Silicon `16–24 GB` unified) | Everything in Tier 1 + ComfyUI + compact single-stage **Wan 2.2 TI2V-5B** (both T2V & I2V, zero custom nodes, ~3–4× faster than 14B!) |
| **Tier 2 — Standard AI Motion (`Wan 2.2 14B I2V`, Recommended on 12–16 GB+)** | **`12 GB`** *(Draft)* · **`16 GB`** *(Final)* | **`24 GB`** *(Draft)* · **`32 GB`** *(Final)* | `~36 GB` | Discrete GPU `16 GB+` VRAM (`NVIDIA RTX 30/40/50`, `AMD RX 7000/9000`, or Apple Silicon `32 GB+` unified) | Everything in Tier 1 + ComfyUI + **Wan 2.2 14B FP8 I2V & pixel-locked FLF2V** + 4-step LightX2V LoRA |
| **Tier 3 — Full Cinema + Talking-Head (`All 14B`)** | **`16 GB`** | **`32 GB`** | `~81 GB` | Discrete GPU `16 GB+` VRAM + `32 GB` system RAM | Everything in Tier 2 + **Wan 2.2 14B T2V** + **Native Audio-Driven S2V-14B** + Wav2Vec2 |

**Critical Windows Storage Guardrail**: Never put `36–81 GB` of models onto a tight `C:` drive without asking! Show free disk space and save the user's chosen directory into Frame-Gen Studio's persistent shared config so **every future workspace and conversation reuses the exact same install**:

```bash
agy-node scripts/studio-cli.mjs config set --runtime-dir "<chosen-large-drive>/frame-gen-runtime"
```

---

## Step 3 — Install Tier 1 Portable Vulkan Tools (`~300 MB`)

Run (works on Windows, macOS via MoltenVK, and Linux):

```bash
agy-node scripts/studio-cli.mjs framegen setup --engine all --with-upscaler
```

Also verify `tooling.browserAvailable === true` (Microsoft Edge or Google Chrome). If false, ask the user to install Edge/Chrome or set `FRAMEGEN_BROWSER_BIN` so zero-FFmpeg WebCodecs MP4 export works.

---

## Step 4 — Install Tier 2 or Tier 3 Local VideoGen Runtime (ComfyUI + Wan 2.2)

1. Check `tooling.uvAvailable`. If `uv` is not installed, guide the user to install Astral's `uv` (`https://docs.astral.sh/uv/getting-started/installation/`) — a single tiny binary that automatically manages isolated Python `3.13` inside `<runtimeDir>/venv` with zero global Python pollution!
   - **Windows (PowerShell)**: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - **macOS / Linux**: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Run the resumable installer (automatically detects `NVIDIA CUDA` / `AMD ROCm` / `Apple MPS` / `CPU`, pins ALL caches strictly inside `<runtimeDir>/cache/`, and **automatically falls back to downloading ComfyUI's GitHub zip archive if `git` is not installed**):

```bash
# Tier 1.5 — Low-VRAM AI Motion (Wan 2.2 TI2V-5B for 6-11 GB VRAM / 16 GB RAM, ~18 GB total)
agy-node scripts/studio-cli.mjs videogen setup --mode ti2v-5b --gpu auto --runtime-dir "<chosen-runtime-dir>" --save-config

# Tier 2 — Standard AI Motion (Wan 2.2 14B I2V + FLF2V for 12-16 GB+ VRAM / 24-32 GB RAM, ~36 GB)
agy-node scripts/studio-cli.mjs videogen setup --mode i2v --gpu auto --runtime-dir "<chosen-runtime-dir>" --save-config

# OR Tier 3 — Full Cinema (Wan 2.2 14B T2V + I2V + Native S2V, ~81 GB)
agy-node scripts/studio-cli.mjs videogen setup --mode all --gpu auto --runtime-dir "<chosen-runtime-dir>" --save-config
```

*(Downloads are 100% resumable via `.part` files — safe to re-run if interrupted.)*

---

## Step 5 — Optional Local Offline Voice Cloning (`voice_cloner` Inside Frame-Gen Directory)

To unlock **100% free, unlimited local zero-shot character voice cloning** (Chatterbox Turbo with `[laugh]`/`[chuckle]`/`[sigh]`/`[gasp]` + Chatterbox Original) cleanly inside Frame-Gen Studio's directory (`<runtimeDir>/voice_cloner`):

1. Confirm the user wants local Chatterbox voice cloning (defaults to `https://github.com/alif1383/voice_cloner.git`, or a custom fork / local path).
2. Run Frame-Gen Studio's built-in installer — it clones `voice_cloner` from GitHub directly into **`<runtimeDir>/voice_cloner`** (inside Frame-Gen's directory, with automatic zero-`git` GitHub zip fallback if `git` is not installed!), builds its isolated Python `3.12` `.venv` with zero-`C:` cache pinning, saves `voiceClonerDir` to `config.json`, and runs `voice-cloner doctor`:

```bash
# Default 1-command install (clones https://github.com/alif1383/voice_cloner.git into <runtimeDir>/voice_cloner):
agy-node scripts/studio-cli.mjs voice-clone setup

# OR pass a custom fork / copy from an existing local checkout into <runtimeDir>/voice_cloner:
agy-node scripts/studio-cli.mjs voice-clone setup --repo "https://github.com/alif1383/voice_cloner.git"
agy-node scripts/studio-cli.mjs voice-clone setup --from-local "<path-to-existing-voice_cloner>"
```

3. Verify with:
```bash
agy-node scripts/studio-cli.mjs voice-clone doctor --json
```

### Alternative Cloud Voices (Optional `GEMINI_API_KEY`)
If the user prefers cloud Gemini 3.8 TTS & Voice Design (or wants zero local voice VRAM usage):
- Instruct them to add `GEMINI_API_KEY=<key>` to `<workspace>/.env` (gitignored).
- Note: live `@google/genai` cloud SDK commands also require `pnpm install` (or `npm install @google/genai`) once inside `<workspace>`, whereas **local `voice_cloner` + built-in `image-generator` + Vulkan RIFE/Real-ESRGAN + ComfyUI Wan 2.2 + WebCodecs MP4 export all work with zero API key and zero `pnpm install`!**

---

## Step 6 — Final Verification

Re-run `doctor --json` and confirm the user's chosen tier (`tiers.liteReady` / `tiers.lowVram5bReady` / `tiers.standardI2vReady` / `tiers.fullCinemaReady`) is `true`:

```bash
agy-node scripts/studio-cli.mjs doctor
```

Then summarize what is ready and offer to start their first video project immediately!
