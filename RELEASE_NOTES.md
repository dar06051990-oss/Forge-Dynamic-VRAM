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
