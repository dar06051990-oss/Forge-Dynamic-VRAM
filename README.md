# Forge Dynamic VRAM

v0.0.31 EXCLUSIVE — for Forge Neo.

LoRA works with ordinary PyTorch FP8 weights (E4M3FN and E5M2). With on-the-fly patching disabled, AIMDO reuses processed weights in VBAR and existing host buffers while the adapter and source weights remain valid. With on-the-fly patching enabled, LoRA runs on a private copy in the computation dtype.

AIMDO-based dynamic memory management for supported Forge ModelPatcher weights. Independent community project; not an official Forge or ComfyUI component.

## Installation

- **From Forge:** Extensions > Install from URL > `https://github.com/dar06051990-oss/Forge-Dynamic-VRAM.git`. Restart the Forge process after installation.
- **Manually:** close Forge, extract the ZIP directly into Forge/extensions/Forge-Dynamic-VRAM, then start Forge normally.

Forge calls the standard install.py automatically. It installs comfy-aimdo==0.6.0 and psutil if missing, using the active Forge Python, uv when available and pip as fallback. Forge itself installs its required torch, comfy-kitchen and safetensors. The extension does not replace these, install optional Nunchaku or bitsandbytes packages, or upgrade unrelated dependencies. The automatic installer checks dependencies on each normal startup without reinstalling working packages. It patches guarded initialization hooks only after dependencies are ready, and backs up the source. It preserves settings and archives old benchmark files rather than deleting reports.

No BAT is needed under normal startup. If --skip-install or --skip-prepare-environment is used, launch once without it or use the manual Install.bat with Forge closed. Uninstall.bat remains available for safe removal: close Forge, run it, then remove the extension before restarting. Disable.bat sets the saved AIMDO option off.

## Switching

There is one option: Settings > Forge Dynamic VRAM > **Dynamic VRAM (AIMDO)**. Enable or disable, Apply settings, then click normal Generate. The current model is unloaded and reloaded under the requested manager before generation; no restart is needed on supported fast-switch configurations. Add `forge_aimdo_experimental` to Quicksettings if desired. The old fast-switch test setting is ignored.

AIMDO is initialized at startup even when the option is off, so native mode restores Forge weight-management hooks but leaves the AIMDO library/device context initialized. GPU Weights per Preset extension is suppressed throughout that session; built-in GPU Weights is available in native mode. Do not switch during independent GPU tasks in extensions. A retained model or modified hook can block the switch. Hires quick-upscale requires one normal Generate first. With conflicting startup memory flags the original restart-based mode is used and the console explains why.

## Requirements and limitations

Compatible Forge Neo, NVIDIA CUDA, PyTorch 2.8+, Windows build 22000+ or supported Linux. CPU mode and expandable segments are incompatible with AIMDO. Keep the system page file enabled. Use ordinary native memory flags for fast switching. The extension retains startup safety probes and warnings but not detailed diagnostics or benchmark UI.

Prequantized NF4 inference requires Forge BnB NF4 Compat and its own dependencies; NF4-targeted LoRA is not supported. Nunchaku INT4 compatibility retains Nunchaku's own quantized offload manager. Unsupported operators and wrappers may fail rather than revert silently to native Forge. Fast switching was validated in both directions on Forge Neo 2.34 with PyTorch 2.15.0+cu134 and RTX 4070, using Krea 2 BF16 and Qwen 2.1 FP16. The RC2 installer and MOSS INT8 generation were also exercised on a separate Forge installation; the temporary image directory required manual creation, unrelated to the AIMDO sampling path. These checks do not constitute exhaustive GPU or clean-venv coverage. GNU GPL-3.0; see LICENSE.

## Manual model unload

The ⏏️ button between UI Preset and Checkpoint (or beside Generate on alternate layouts) unloads Forge-managed models from VRAM and RAM using the active memory manager. It works in native Forge and AIMDO modes, uses the generation queue, and reports the result in the console only. The next Generate reloads the selected model. Other extensions may retain their own models; the button reports retained references rather than claiming a complete unload.
