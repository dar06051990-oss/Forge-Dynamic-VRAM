# v0.0.29-test1 — NF4 experiment

First experimental adapter for already-quantized uint8 NF4 from Forge BnB NF4 Compat.
Packed data and nested quantization tensors use the existing AIMDO allocation, transfer and lease machinery. Native Forge memory-manager fallback remains disabled. BnB's own matmul remains the compute kernel.

Initial scope: inference without NF4-targeted LoRA. FP4, on-load quantization and Nunchaku are not supported by this test. Existing formats keep their previous paths. GPU correctness and performance have not yet been verified; compare an identical seed and settings against native Forge. Do not publish as stable.

Install over v0.0.28 (or replace the extension files with this branch), then fully restart Forge. Test the NF4 checkpoint without LoRA first, repeat the same generation, then switch to an ordinary model. Check the log for v0.0.29-test1 and VBAR stats.
