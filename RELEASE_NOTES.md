# Forge Dynamic VRAM v0.0.31 EXCLUSIVE

## Changes

- Added a compact ⏏️ button between UI Preset and Checkpoint, with a fallback next to Generate on alternate layouts.
- Manually unload Forge-managed models from VRAM and RAM in both AIMDO and native Forge modes.
- Use the normal generation queue and Forge's unload API; clear conditioning caches and report the result or retained references in the console only.
- Preserve the selected checkpoint, prompts and generation settings. The next Generate reloads the model.
- No changes to the AIMDO memory-management core or dependencies.

## Validation and limitations

The button was checked by the user in Forge Neo. Eight targeted automated tests cover unloading, conditioning caches, retained references, worker errors and the console-only UI. Independent models held by other extensions may remain in memory. Previous v0.0.30 compatibility and testing limitations still apply.

# Forge Dynamic VRAM v0.0.30 EXCLUSIVE

- Support LoRA on ordinary torch.float8_e4m3fn and torch.float8_e5m2 weights. Offline patches reuse processed VBAR pages and eligible existing Dynamic Pins buffers. Online wrappers operate on private compute tensors.
- Invalidate processed data on source changes and retire previous adapter state on a patch UUID change. Preserve the packed Comfy-Kitchen path.
- Finish deferred VBAR leases through their CUDA events before sampler memory analysis. This resolves pin_count warnings from the previous forward without filtering AIMDO diagnostics.
- Release failed host registration views before retrying and resolve Ruff F821.

## Validation

Forge Neo 2.34 on RTX 4070, 720x1280. Kreamania V7c FP8 repeated exactly across adapter removal and reconnection, model changes and manager handoff. Artius MOSS INT8 used the existing ring in a memory-constrained test process after the external RAM guard stopped default runs. E5M2, W4A8, W6A8, MXFP8 and NVFP4 received targeted component checks. Full checkpoint coverage varies by format.

# Forge Dynamic VRAM v0.0.29

First regular release following the v0.0.28 experimental pre-release.

## Changes
- Automatic extension installation through Forge's standard install.py (manual ZIP or Extensions installation).
- Install comfy-aimdo 0.6.0 and missing psutil into the active Forge environment; uv with pip fallback. Do not replace Torch or Comfy-Kitchen.
- Single Dynamic VRAM (AIMDO) setting: switch managers before the next normal Generate without restarting Forge on supported configurations.
- Restore native Forge weight-management hooks and saved GPU Weights when switching off.
- Prequantized NF4 inference with the separate BnB NF4 Compat extension.
- Quiet normal console output; benchmark UI removed from the regular release. Prior experimental branches retained.

## Installation
Install from URL: https://github.com/dar06051990-oss/Forge-Dynamic-VRAM.git or extract the release ZIP into Forge/extensions. Fully restart Forge after installing. No manual BAT installation is required with normal Forge dependency installation enabled.

## Validation and limitations
Fast switching in both directions was tested on RTX 4070, Forge Neo 2.34 and PyTorch 2.15.0+cu134 with Krea 2 BF16 and Qwen 2.1 FP16. RC2 automatic installation and MOSS INT8 generation were exercised on a separate Forge installation; Forge's missing temporary image directory required manual creation. Automated installer and switching tests passed. A completely new RC2 venv and every GPU/model combination have not been independently validated.

AIMDO's native library remains initialized in both modes. GPU Weights per Preset is suppressed during fast switching; built-in GPU Weights works in native mode. Conflicting startup flags may require restart-based switching. NF4 LoRA is not supported. Nunchaku INT4 retains its own quantized offload mechanism and requires its own compatible installation. See README for details.
