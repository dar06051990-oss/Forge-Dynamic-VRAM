# Forge Dynamic VRAM

**Experimental — v0.0.28 EXCLUSIVE**

A community experiment integrating ComfyUI's AIMDO-based dynamic memory management into Forge Neo. For supported native ModelPatcher models, exclusive mode replaces Forge's original weight loading/budget/offload policy rather than running two memory managers together. CUDA computation, attention and the existing allocator remain in Forge.

This is not a complete port of ComfyUI ModelPatcherDynamic. It is not an official Forge or ComfyUI project. Use a separate test installation and keep backups.

## Requirements

- Compatible Forge Neo revision and NVIDIA CUDA GPU.
- PyTorch 2.8 or newer; tested primarily on a single RTX 4070 with 12 GB VRAM and approximately 32 GB RAM.
- Windows build 22000 or newer (or a supported Linux environment; Windows BAT launchers are provided).
- The installer installs `comfy-aimdo==0.6.0` without replacing dependencies. Do not mix the experiment with CPU mode or expandable segments.

## Installation

1. Close Forge completely. Back up any existing extension directory **outside** `extensions`.
2. Extract the release ZIP so that the folder is `Forge/extensions/Forge-Dynamic-VRAM`. Do not nest the repository or release directory a second time.
3. Run `Install.bat` (or `manage.py install` using Forge's Python). The guarded installer patches the initialization hooks and backs up the original source.
4. Start Forge, enable **Settings > Forge Dynamic VRAM**, apply settings, then fully close and restart Forge.
5. Confirm the console reports v0.0.28 EXCLUSIVE.

To disable the experiment, run `Disable.bat` and restart. To remove the initialization hooks, run `Uninstall.bat` before removing the extension. The scripts do not uninstall packages or delete model files. Do not disable your OS page file.

## What is new in v0.0.28

- Inactive dirty ModelMMAP working sets use the existing RAM cleanup headroom (10% of RAM, clamped to 2–10 GiB) instead of a separate fixed 6 GiB threshold.
- Incoming and shared mappings remain protected; synchronization and cleanup under memory pressure remain in place.
- The previous VBAR priority policy, quantization and LoRA handling remain unchanged.
- Includes the native txt2img benchmark with model, VAE/text encoder, LoRA and repeat options.

## Known limitations

Support is limited to tested model patchers and operators. ControlNet, arbitrary third-party weight wrappers and some quantization/LoRA combinations are not supported. Unsupported cases can fail instead of silently switching back to the original manager. Performance varies by architecture; some runs may be slower than native Forge. High RAM pressure and paging are possible.

A local benchmark session reported 100/100 successful generations across nine models and seven architecture families. This is a result on one configuration, not a guarantee of general stability or performance. The source archive includes historical Russian documentation (`README_RU.txt`) and current benchmark instructions (`BENCHMARK_RU.txt`).

## License

GNU GPL version 3; see the LICENSE included with the source archive. Third-party components retain their licenses.

## Releases

The v0.0.28 release is designated a **pre-release**, not a stable version. The original verified archive will be published without modifications to its source files.
