# Third-Party Notices & Model Licenses

Frame-Gen Studio bundles pure-JavaScript tooling and orchestrates optional locally downloaded open-source models and binaries. Each third-party component retains its original license:

## Bundled Pure-JS Vendor Modules (`engine/vendor/`)
- **TypeScript** (`typescript`) — Apache License 2.0 (Microsoft Corporation)
- **mp4-muxer** (`mp4-muxer`) — MIT License (Vanilagy)
- **isomorphic-git** (`vendor/isomorphic-git`) — Pure-JS Git-compatible VCS fallback (MIT)

## Optional Locally Downloaded Vulkan Binaries (`framegen setup`)
- **nihui/rife-ncnn-vulkan** — MIT License (nihui)
- **TNTwise/rife-ncnn-vulkan** — MIT License (TNTwise / Practical-RIFE contributors)
- **xinntao/Real-ESRGAN** (`realesrgan-ncnn-vulkan`) — BSD 3-Clause License (Xintao Wang)

## Optional Locally Downloaded Video Diffusion Runtime (`videogen setup`)
- **ComfyUI** (`Comfy-Org/ComfyUI`) — GNU General Public License v3.0 (GPL-3.0)
- **Wan 2.2 14B FP8 & Wan 2.1 VAE** (`Alibaba Wan-Video` / `Comfy-Org` repackaged) — Apache License 2.0
- **UMT5-XXL** — Apache License 2.0
- **Wav2Vec2 Large English** — Apache License 2.0
- **LightX2V 4-Step Distillation LoRAs** — Upstream model card license (Hugging Face)

## Optional Local Voice Cloning (`voice-clone setup`)
- **Chatterbox TTS** (`resemble-ai/chatterbox`) — MIT License (Resemble AI)

## Optional Public-Domain / Creative Commons Foley (`fetch_cc0_sfx.mjs`)
- **Internet Archive** & **Wikimedia Commons** audio clips are fetched on demand with license metadata reported per file (CC0 / Public Domain / CC-BY / CC-BY-SA). Verify attribution requirements for any CC-BY / CC-BY-SA audio clips included in commercial distributions.
