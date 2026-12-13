# Forge Dynamic VRAM

v0.0.29-rc1 — release candidate for Forge Neo.

AIMDO-based dynamic memory management for supported Forge ModelPatcher weights. This is an independent community project, not an official Forge or ComfyUI component. Forge retains its CUDA computations and attention backends.

## Installation

1. Close Forge. If updating, back up the old extension outside the extensions directory.
2. Install via Extensions > Install from URL, or extract the ZIP into Forge/extensions/Forge-Dynamic-VRAM (one directory level).
3. Start Forge normally. The standard extension installer installs the required AIMDO version and guarded initialization hooks automatically. It does not replace PyTorch or CUDA dependencies.
4. In Settings > Forge Dynamic VRAM, enable Dynamic VRAM (AIMDO), apply settings and fully restart Forge. Existing enabled settings are preserved.
5. The console displays `[Forge Dynamic VRAM] v0.0.29-rc1: AIMDO enabled`.

If automatic installation is skipped (e.g. --skip-install), run Install.bat manually with Forge closed. The manual installer also remains available for repair. Disable via Settings or Disable.bat and fully restart. To uninstall, close Forge, run Uninstall.bat and remove the extension directory before restarting. No model files or dependencies are removed by these scripts.

The installer preserves old benchmark files from an overlaid test build in test-build-backup; existing benchmark-results remain untouched.

## Requirements

- Compatible Forge Neo, NVIDIA CUDA, PyTorch 2.8+.
- Windows build 22000+ or supported Linux (use Forge Python to run manage.py install for manual Linux installation).
- comfy-aimdo==0.6.0, installed without dependency upgrades.
- CPU mode and expandable segments are incompatible with AIMDO. Keep the system page file enabled.

## What's new

- Prequantized bitsandbytes NF4 inference through AIMDO with Forge BnB NF4 Compat. NF4-targeted LoRA, FP4 and on-load BnB quantization are not supported by this adapter.
- Nunchaku INT4 inference can coexist with AIMDO on the tested Forge revision: Nunchaku retains its own quantized layer offloading; AIMDO manages supported ordinary layers, encoders and VAE. This is not full AIMDO control of Nunchaku.
- Automatic installation, concise console, no benchmark UI or benchmark runtime in the release build. Diagnostic builds remain available separately. Startup smoke tests still execute; failures and warnings remain visible.

## Limitations

Only supported operators and patchers are managed; unsupported cases fail rather than silently reverting to Forge's native weight manager. ControlNet, arbitrary third-party wrappers and some quantization/LoRA combinations remain unsupported. Performance and RAM pressure vary. Tested on RTX 4070, Forge Neo 2.33.1, PyTorch 2.14.0+cu130; not a guarantee of other setups. The release packaging changes still require a real Forge startup/generation check.

## License

GNU GPL-3.0; see LICENSE. Third-party components retain their licenses.
