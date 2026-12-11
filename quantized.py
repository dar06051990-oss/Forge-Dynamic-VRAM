"""Packed tensor geometry for AIMDO; keep Comfy-Kitchen's original layout."""
import dataclasses
import torch

# Adapted from ComfyUI comfy/memory_management.py: vram_aligned_size /
# interpret_gathered_like (GPL-3.0-or-later, Copyright ComfyUI contributors).

SUPPORTED_LAYOUTS = {'TensorWiseINT8Layout','TensorCoreFP8Layout','TensorCoreFP8E4M3Layout','TensorCoreFP8E5M2Layout','TensorCoreMXFP8Layout','TensorCoreNVFP4Layout','TensorCoreConvRotW4A4Layout','AsymW4A8Int8Layout'}


def components(weight):
    if weight._layout_cls not in SUPPORTED_LAYOUTS or not dataclasses.is_dataclass(weight._params):
        raise ValueError('unsupported quantization layout')
    attrs, _ = weight.__tensor_flatten__()
    result={('weight' if attr=='_qdata' else 'scale:'+attr.removeprefix('_param_')):getattr(weight,attr) for attr in attrs}
    if any(type(t) not in (torch.Tensor,torch.nn.Parameter) or not t.is_contiguous() or t.device.type!='cpu' or not t.numel() for t in result.values()):
        raise ValueError('quantized components must be contiguous CPU tensors')
    return result


def normalize(t):
    if not t.is_inference():return t
    with torch.inference_mode(False),torch.no_grad():
        return torch.empty(0,dtype=t.dtype,device='cpu').set_(t.untyped_storage(),t.storage_offset(),t.shape,t.stride())


def rebuild(original,parts,constructor):
    attrs, ctx = original.__tensor_flatten__()
    actuals={attr:parts['weight' if attr=='_qdata' else 'scale:'+attr.removeprefix('_param_')] for attr in attrs}
    return constructor.__tensor_unflatten__(actuals,ctx,0,0)


def eligible_layer(layer,classes):
    # The mixed_precision_ops factory constructs a new Linear/Embedding class
    # for each model. Match its defining factory, not all torch.nn.Linear subclasses.
    t=type(layer)
    return t in classes or (t.__module__=='backend.operations_mixed_precision' and t.__qualname__.startswith('mixed_precision_ops.<locals>.MixedPrecisionOps.') and t.__name__ in ('Linear','Embedding'))
