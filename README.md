# Frame-Gen Studio — Standalone Antigravity Plugin

Create smooth **30–60 FPS `1080p` cinema & 3D animated MP4 videos** locally on your own GPU—without needing global Node.js, pnpm, FFmpeg, or Git installed.

Frame-Gen Studio combines **continuity-locked Gate 0 hero staging**, **local cross-platform Wan 2.2 real-motion video diffusion** (both full **14B FP8** T2V/I2V/FLF2V/S2V and compact **Low-VRAM `TI2V-5B`** for `6–8 GB` VRAM / `16 GB` RAM systems), **Vulkan GPU RIFE frame interpolation**, **`2×`/`4×` Real-ESRGAN super-resolution**, **ACES-style filmic grading & halation**, **local offline Chatterbox voice cloning**, **real CC0 & procedural Foley/BGM**, and **zero-FFmpeg WebCodecs MP4 export**.

---

## Example Videos Generated With This Plugin

Click any thumbnail below to watch the full rendered MP4 on Google Drive:

| Video | Thumbnail (Click to Watch on Google Drive) | Highlights |
| :--- | :---: | :--- |
| **Biscuit's Sunny Day** *(Stage 2 Final `14B` · `1080p @ 30 FPS`, `33.9 s`)* | [![Biscuit's Sunny Day — 3D Pixar Edition](assets/demo-biscuit-sunny-day.jpg)](https://drive.google.com/file/d/16RDKTfZz-OFbTMYx-gqK-EtIJ7xgzjYM/view?usp=sharing) | Un-distilled 20-step Wan 2.2 **14B** (`1024×576`) + Vulkan RIFE `15→30 FPS` + `2× Real-ESRGAN` (`2048×1152→1080p`) + custom cloned puppy & narrator voices + matched Foley & 3-act acoustic BGM · [**Watch 14B 1080p Final**](https://drive.google.com/file/d/16RDKTfZz-OFbTMYx-gqK-EtIJ7xgzjYM/view?usp=sharing) |
| **Biscuit's Sunny Day — Low-VRAM `TI2V-5B` Mode** *(`6–8 GB` VRAM · `1080p @ 30 FPS`, `33.9 s`)* | [![Biscuit's Sunny Day — Low-VRAM TI2V-5B Edition](assets/demo-biscuit-ti2v-5b.jpg)](https://drive.google.com/file/d/1-MKwhp2ZEscv2c_9ltfvBJjFVE8NwjDw/view?usp=sharing) | Generated on the lower-end **Wan 2.2 `TI2V-5B`** pipeline (`--low-vram`, `832×480` + RIFE `15→30 FPS` + `2× Real-ESRGAN`). **Quality note**: the video looks good overall, though it needs more prompt/seed fine-tuning to turn out well in more complicated or longer scenes compared to 14B · [**Watch Low-VRAM TI2V-5B Video**](https://drive.google.com/file/d/1-MKwhp2ZEscv2c_9ltfvBJjFVE8NwjDw/view?usp=sharing) |
| **Sir Leo & the Dragon of Whispering Woods** *(Real-Time `30 FPS`, `63.0 s`)* | [![Sir Leo & the Dragon of Whispering Woods](assets/demo-knight-dragon-quest.jpg)](https://drive.google.com/file/d/1GpHUBmjtro7R2VPR2slaIKJ8RRjlv4Kt/view?usp=sharing) | 14-shot hybrid I2V + pixel-locked FLF2V medieval fantasy short (day → starry midnight camp → morning departure → fire hiccup → victory parade) · [**Watch Video**](https://drive.google.com/file/d/1GpHUBmjtro7R2VPR2slaIKJ8RRjlv4Kt/view?usp=sharing) · [**Browse All 26 Gate-0 Hero Stills**](https://drive.google.com/drive/folders/11b5HhdAPORNWZrpDc2uipgivuJ3QVR4f) |
| **Mochi's Moonlit Garden v2** *(Real-Time `30 FPS`, `30.0 s`)* | [![Mochi's Moonlit Garden v2](assets/demo-mochi-moonlit-garden.jpg)](https://drive.google.com/file/d/163C6jByCrasNQ_aSGJX9qhnHBZh9iAsA/view?usp=sharing) | Continuity-locked Pixar 3D bedtime short demonstrating `1:3` proportional scale lock across cuts, warm fireflies, and smooth Vulkan RIFE `v4.26` interpolation · [**Watch Video**](https://drive.google.com/file/d/163C6jByCrasNQ_aSGJX9qhnHBZh9iAsA/view?usp=sharing) |

---

## How the Three-Gate Workflow Works

1. **Gate 0 — Hero Stills First**: The agent generates a Master Design Sheet + shot hero stills (using Antigravity's built-in `image-generator` with zero API key), runs an 8-point continuity audit, and pauses for your approval before touching your GPU.
2. **Gate 1 — Fast Draft (`720p @ 30 FPS`)**: Renders a quick 4-step LightX2V LoRA draft + Vulkan RIFE smoothing + custom voices/Foley/BGM so you can verify pacing, animation, and audio sync in minutes.
3. **Gate 2 — Stage 2 Final Master (`1080p @ 30 FPS`)**: After you approve the draft, renders the full `1024×576` 20-step un-distilled Wan 2.2 master → Vulkan RIFE `30 FPS` → `2× Real-ESRGAN` (`2048×1152`) → filmic S-curve + halation grade → supersampled `1080p` fast-start MP4.

---

## System Requirements — RAM, VRAM & Disk Breakdown

> **No API Keys Required**: Inside Antigravity, the entire pipeline runs with **$0 API keys** — hero photos use Antigravity's built-in `image-generator` subagent, video diffusion runs locally via Wan 2.2, interpolation/upscaling run locally via Vulkan RIFE & Real-ESRGAN, voices run locally via [`alif1383/voice_cloner`](https://github.com/alif1383/voice_cloner), SFX/BGM are CC0/procedural, and MP4 export runs locally via Edge/Chrome WebCodecs.
>
> **VRAM Is Not Additive**: Frame-Gen Studio runs **strictly one local GPU workload at a time** (ComfyUI unloads cleanly before RIFE, Real-ESRGAN, or `voice_cloner` runs), so **`6–8 GB VRAM` + `16 GB RAM`** runs the new **Low-VRAM `TI2V-5B`** pipeline end-to-end, while **`16 GB VRAM` + `32 GB RAM`** runs the full **14B** cinema master end-to-end.

### Minimum & Recommended Requirements Per Stage

| Stage / Mode | Min VRAM | Min System RAM | Recommended | Disk Space | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Low-VRAM Mode — Wan 2.2 `TI2V-5B`** *(`832×480`, 20-step single-stage, `--low-vram`)* | **`6–8 GB`** | **`16 GB`** | `8–12 GB` VRAM · `16–24 GB` RAM | **`~18 GB`** | Built for lower-end laptops & GPUs (zero custom nodes; CPU UMT5 offload + `--lowvram` + RIFE `30 FPS` + `2× Real-ESRGAN`; Apple Silicon: **`16 GB`** unified). [**Sample Video (Biscuit TI2V-5B)**](https://drive.google.com/file/d/1-MKwhp2ZEscv2c_9ltfvBJjFVE8NwjDw/view?usp=sharing) — looks good overall, though it needs more prompt/seed fine-tuning to turn out well in more complicated or longer scenes |
| **Stage 1 — Wan 2.2 14B FP8 Draft** *(`832×480`, 4-step LoRA, 49–81f)* | **`12 GB`** *(offloaded)* | **`24 GB`** | `16 GB` VRAM · `32 GB` RAM | `~36 GB` *(I2V)* · `~81 GB` *(All)* | Uses ComfyUI `--cache-none` + `VAEDecodeTiled`; dual-expert UNet + UMT5 offload via RAM |
| **Stage 2 — Wan 2.2 14B FP8 Final** *(`1024×576`, 20-step, 81–97f)* | **`16 GB`** | **`32 GB`** | `16–24 GB+` VRAM · `32 GB+` RAM | Included above | Verified zero-OOM on 16 GB RX 9070 XT + 32 GB RAM; Apple Silicon: **`32 GB`** min (`48–64 GB` rec) unified |
| **Optional — [Local Voice Cloning](https://github.com/alif1383/voice_cloner)** *([`alif1383/voice_cloner`](https://github.com/alif1383/voice_cloner), Chatterbox)* | **`4 GB`** *(or CPU)* | **`8 GB`** | `6–8 GB` VRAM · `16 GB` RAM | `~4–6 GB` | Turbo (350M) & Original (500M); runs sequentially before/after video diffusion |

### Install Tiers (Don't Download 81 GB Upfront)

Pick the tier that matches your hardware and disk space (the agent checks `doctor --json` automatically and selects **Tier 1.5 Low-VRAM `TI2V-5B`** on machines with `< 12 GB` VRAM or `< 24 GB` RAM):

| Tier | Disk Space | Recommended Hardware | Capabilities |
| :--- | :---: | :--- | :--- |
| **Tier 1 — Lite** | `~300 MB` | Any Windows, macOS, or Linux machine (`8–16 GB` RAM, `4 GB+` GPU or CPU) | Contact sheets & image sequences → Vulkan RIFE `60 FPS` → `2×` Real-ESRGAN → Themes/VFX/Audio → `1080p` WebCodecs MP4 (**zero Python/ComfyUI needed**) |
| **Tier 1.5 — Low-VRAM AI Motion (`Wan 2.2 TI2V-5B`)** | **`~18 GB`** | **`6–11 GB` VRAM GPUs** (`NVIDIA RTX 3060/4060/4070 8–12 GB`, `AMD RX 6600/7600`, or `Apple Silicon 16–24 GB` unified) + **`16 GB` RAM** | Everything in Tier 1 + ComfyUI + compact **Wan 2.2 TI2V-5B** (both T2V & I2V, `--low-vram` offload, zero custom nodes). [**Watch Low-VRAM Sample**](https://drive.google.com/file/d/1-MKwhp2ZEscv2c_9ltfvBJjFVE8NwjDw/view?usp=sharing) *(good overall quality, though more complicated or longer scenes need extra prompt/seed fine-tuning to turn out well)* |
| **Tier 2 — Standard AI Motion (`Wan 2.2 14B I2V`, Recommended on 12–16 GB+)** | `~36 GB` | Discrete GPU with `12–16 GB+` VRAM (`NVIDIA RTX 30/40/50` CUDA, `AMD RX 7000/9000` ROCm, or `Apple Silicon 32 GB+` unified) + `24–32 GB` RAM | Everything in Tier 1 + ComfyUI + **Wan 2.2 14B FP8 I2V & pixel-locked FLF2V** + 4-step LightX2V LoRA |
| **Tier 3 — Full Cinema + Talking-Head (`All 14B`)** | `~81 GB` | Discrete GPU `16 GB+` VRAM + `32 GB` RAM | Everything in Tier 2 + **Wan 2.2 14B T2V** + **Native Audio-Driven S2V-14B** + Wav2Vec2 |

### Cross-Platform GPU Matrix

| Platform & GPU | Video Diffusion (Stage 0) | Frame-Gen & Upscaling (Stages 2–2.5) |
| :--- | :--- | :--- |
| **Windows / Linux + NVIDIA RTX** | Auto-detected PyTorch CUDA (`cu128`) | Native Vulkan (`rife-ncnn-vulkan` & `realesrgan-ncnn-vulkan`) |
| **Windows + AMD Radeon RX 7000/9000** | Auto-detected ROCm (`rocm10.0.0`, `gfx1201`/`gfx1100`) | Native Vulkan |
| **Linux + AMD Radeon** | Auto-detected ROCm (`rocm6.3`) | Native Vulkan |
| **macOS Apple Silicon** | Auto-detected MPS (`--force-fp16`) | MoltenVK Vulkan |
| **Any CPU-only Host** | CPU fallback (or Tier 1 Lite) | CPU fallback (`gpuId: -1`) |

---

## Zero-Node / Zero-Git Standalone Quickstart

### Prerequisites
- **Antigravity** (provides built-in `agy-node` via `bootstrap-node.cmd` / `bootstrap-node.sh` and built-in `image-generator`)
- **Microsoft Edge or Google Chrome** (already installed on most desktops — powers zero-FFmpeg WebCodecs MP4 export)
- *(Tier 2/3 & Local Voice Cloning only)*: [**`uv`**](https://docs.astral.sh/uv/getting-started/installation/) — a single binary that provisions isolated Python virtual environments without touching system Python. **Git is NOT required** (Frame-Gen Studio automatically falls back to pure-JS `isomorphic-git` for VCS and GitHub zipball downloads for ComfyUI / `voice_cloner`).

### 1. Install the Plugin
Copy or install `frame-gen-studio/` into your Antigravity plugins folder (`~/.gemini/config/plugins/frame-gen-studio/`), then enable **Frame-Gen Studio** in Customizations.

### 2. Run Automated Setup With the Agent
Ask the agent:
> **"Set up Frame-Gen Studio on my machine"**

The agent follows `skills/frame-gen-setup/SKILL.md` automatically:
1. Bootstraps `agy-node` and runs `doctor --json` to detect your GPU, browser, and free disk space.
2. Asks which tier you want (**Lite / Low-VRAM TI2V-5B / Standard 14B I2V / Full Cinema**) — automatically recommending **Low-VRAM `TI2V-5B`** on machines with `< 12 GB` VRAM or `< 24 GB` RAM — and which high-capacity drive/directory to store models in (saved once in your OS config file so **all projects and conversations share one runtime** without duplicating 80 GB!).
3. Runs the exact resumable setup commands:
   ```bash
   # Tier 1: Portable Vulkan RIFE + Real-ESRGAN (~300 MB)
   agy-node scripts/studio-cli.mjs framegen setup --engine all --with-upscaler

   # Tier 1.5 (Lower-End 6-11 GB VRAM / 16 GB RAM): Compact Wan 2.2 TI2V-5B (~18 GB)
   agy-node scripts/studio-cli.mjs videogen setup --mode ti2v-5b --gpu auto --runtime-dir "<your-large-drive>/frame-gen-runtime" --save-config

   # OR Tier 2 (12-16 GB+ VRAM / 24-32 GB RAM; or --mode all for Tier 3): Wan 2.2 14B FP8
   agy-node scripts/studio-cli.mjs videogen setup --mode i2v --gpu auto --runtime-dir "<your-large-drive>/frame-gen-runtime" --save-config
   ```

---

## Optional Add-On: Local Offline Voice Cloning (`voice_cloner`)

Clone expressive character voices (Chatterbox Turbo with `[laugh]`, `[chuckle]`, `[sigh]`, `[gasp]` + Chatterbox Original) locally on your GPU for **$0**—automatically cloned from [`alif1383/voice_cloner`](https://github.com/alif1383/voice_cloner) and installed directly **inside Frame-Gen Studio's runtime directory** (`<runtimeDir>/voice_cloner`):

```bash
# 1-command install (clones https://github.com/alif1383/voice_cloner.git into <runtimeDir>/voice_cloner — works with or without Git!):
agy-node scripts/studio-cli.mjs voice-clone setup

# Verify GPU compute & round-trip diagnostics:
agy-node scripts/studio-cli.mjs voice-clone doctor --json
```

*(If you already cloned `voice_cloner` elsewhere on disk, pass `--from-local "<path>"` to copy and wire it cleanly inside `<runtimeDir>/voice_cloner`.)*

### Optional Cloud Voices (`GEMINI_API_KEY`)
Prefer cloud Gemini 3.8 TTS & Voice Design instead of local Chatterbox?
1. Add `GEMINI_API_KEY=<your-key>` to `<workspace>/.env` (gitignored; never committed).
2. Run `pnpm install` once inside `<workspace>` to install `@google/genai`.

---

## Environment Variables & Shared Config

All paths are **100% dynamic** — zero hardcoded drive letters:

| Variable / Config Key | Purpose |
| :--- | :--- |
| `FRAMEGEN_CONFIG_PATH` | Override OS-standard `config.json` path (`%LOCALAPPDATA%\frame-gen-studio\config.json` on Win, `~/Library/Application Support/frame-gen-studio/config.json` on macOS, `~/.config/frame-gen-studio/config.json` on Linux) |
| `VIDEOGEN_RUNTIME_DIR` | Override shared ComfyUI + Python venv + Wan 2.2 models directory (all pip/uv/HF/temp caches are pinned strictly inside `<runtimeDir>/cache/` so Windows `C:` stays clean) |
| `FRAMEGEN_TOOLS_DIR` | Override portable Vulkan RIFE + Real-ESRGAN directory |
| `FRAMEGEN_GPU_VENDOR` | Override GPU auto-detection (`auto`, `nvidia`, `amd`, `apple`, `cpu`) |
| `FRAMEGEN_BROWSER_BIN` | Override Edge/Chrome binary path for headless WebCodecs export |
| `VOICE_CLONER_BIN` / `VOICE_CLONER_ROOT` / `VOICE_CLONER_REPO_URL` | Override local `voice-cloner` binary, directory, or default GitHub repo URL |
| `COMFYUI_URL` | Point Stage 0 to an existing remote or local ComfyUI server |

Manage persistent defaults anytime with:
```bash
agy-node scripts/studio-cli.mjs config get
agy-node scripts/studio-cli.mjs config set --runtime-dir "<path>" --voice-cloner-dir "<path>"
```

---

## Troubleshooting

- **Windows `C:` drive low on space**: Always point `--runtime-dir` to a secondary high-capacity drive (e.g. `D:\frame-gen-runtime`). Frame-Gen Studio pins `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TEMP`, and `TMP` strictly inside `<runtimeDir>/cache/`.
- **Animal / creature / cartoon characters on Stage 2 Final**: Always pass `--skip-lipsync` (`render --project <id> --stage final --skip-lipsync`) so human lip-sync (`latentsync`) does not distort non-human faces.
- **No `git` or `node` installed**: Run `<plugin-root>/scripts/bootstrap-node.cmd` (Windows) or `bootstrap-node.sh` (macOS/Linux) once to register `agy-node`. Both `vcs.mjs` (via bundled `isomorphic-git`) and ComfyUI / `voice_cloner` setup (via GitHub zip fallback) work cleanly without Git.
- **GPU Out-of-Memory (OOM)**: Never run two local GPU workloads simultaneously (Wan 2.2, RIFE, Lip-Sync, Chatterbox). Keep tiled VAE enabled (default) and use `832×480` drafts before `1024×576` finals.

See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) and [LICENSE](./LICENSE) for full licensing details.
