# Forge Dynamic VRAM v0.0.28 EXCLUSIVE — Experimental

Initial public **pre-release** of the experimental AIMDO integration for Forge Neo.

- Uses the existing RAM cleanup headroom instead of a fixed 6 GiB threshold for inactive dirty ModelMMAP working sets.
- Retains v0.0.27 VBAR priority policy, quantization and LoRA handling.
- Includes native txt2img benchmark with model, VAE/text encoder, LoRA and repeat options.
- Local benchmark: 100 successful generations out of 100, nine models and seven architecture families on one configuration. This is not a guarantee of compatibility or speed on other hardware.
- The release ZIP is the original tested archive, not a rebuild.

**Experimental.** Use a separate Forge installation and keep backups. Review README.md and BENCHMARK_RU.txt, including unsupported operators and memory pressure caveats. Use Disable.bat to disable, or Uninstall.bat to remove bootstrap hooks. Requires compatible Forge Neo, NVIDIA CUDA, PyTorch 2.8+ and Windows build 22000+ or supported Linux. GPL-3.0 source license.

The import workflow checks the archive SHA256, ZIP CRC and Python syntax. It does not execute GPU generation tests.
