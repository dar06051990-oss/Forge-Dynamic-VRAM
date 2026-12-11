"""CPU weights with reliable mutation counters, preserving their backing storage."""
import torch
import weakref


def aligned(n):
    return (n + 511) & ~511


def canonical_parameter(parameter):
    if not parameter.is_inference():
        return parameter
    # Read-only inference weights: create an ordinary Tensor on the same
    # storage, rather than faulting/copying the entire mmap into anonymous RAM.
    # Strict mode does not support LoRA or mutation through external aliases.
    if parameter.device.type != 'cpu' or not parameter.is_contiguous():
        raise RuntimeError('AIMDO requires contiguous CPU inference weights')
    with torch.inference_mode(False), torch.no_grad():
        view = torch.empty(0,dtype=parameter.dtype,device='cpu')
        view.set_(parameter.untyped_storage(),parameter.storage_offset(),parameter.shape,parameter.stride())
        return torch.nn.Parameter(view,requires_grad=parameter.requires_grad)


def layout(named):
    offset=0
    items={}
    for name,p in named:
        size=p.numel()*p.element_size()
        items[name]=(offset,size,p.dtype,tuple(p.shape))
        offset+=aligned(size)
    return items,offset


def move_fixed_to_cpu(root):
    """Retire only actual device allocations; never rewrap CPU packed weights.

    Dynamic weights already have their canonical CPU backing. Calling Module.to
    on the whole model would invoke _apply on every wrapper, even CPU -> CPU.
    Materialize only non-CPU fixed parameters/buffers outside inference mode.
    """
    moved = {}
    count = 0
    with torch.inference_mode(False), torch.no_grad():
        for layer in root.modules():
            for name, p in tuple(layer._parameters.items()):
                if p is None or p.device.type == 'cpu':
                    continue
                if type(p) is not torch.nn.Parameter:
                    raise RuntimeError('AIMDO cannot retire non-CPU packed/custom parameter')
                key = id(p)
                if key not in moved:
                    moved[key] = torch.nn.Parameter(p.to(device='cpu'), requires_grad=p.requires_grad)
                    count += 1
                layer._parameters[name] = moved[key]
            for name, b in tuple(layer._buffers.items()):
                if b is None or b.device.type == 'cpu':
                    continue
                key = id(b)
                if key not in moved:
                    moved[key] = b.to(device='cpu')
                    count += 1
                layer._buffers[name] = moved[key]
    return count


def embedding_forward_bridge(original, device):
    """Bridge integer indices, not weights; preserve the caller's output device."""
    def forward(*args, **kwargs):
        key = None if args else ('input' if 'input' in kwargs else 'x')
        x = args[0] if args else kwargs.get(key)
        if (not torch.is_tensor(x) or x.device.type != 'cpu'
                or x.device == device or x.dtype not in (torch.int32, torch.int64)):
            return original(*args, **kwargs)
        indices = x.to(device=device)
        if args:
            result = original(indices, *args[1:], **kwargs)
        else:
            result = original(**{**kwargs, key: indices})
        # Qwen vision interpolation creates its coefficients on CPU as well.
        # Preserve that contract, without moving the entire embedding weight.
        return result.to(device=x.device)
    return forward


def install_embedding_bridge(layer, device, forward=None):
    had_forward = 'forward' in layer.__dict__
    previous = layer.__dict__.get('forward')
    wrapped = embedding_forward_bridge(forward or layer.forward, device)
    wrapped._aimdo_previous_forward = (had_forward, previous)
    layer.forward = wrapped
    layer_ref, wrapper_ref = weakref.ref(layer), weakref.ref(wrapped)
    def restore():
        target, current = layer_ref(), wrapper_ref()
        if target is not None and current is not None and target.__dict__.get('forward') is current:
            had, old = current._aimdo_previous_forward
            if had:
                target.forward = old
            else:
                del target.forward
    return restore


def prepare_clip_embeddings(root):
    """Match ClipEngine.encode_with_transformers before freezing VBAR geometry."""
    added = 0
    aliases = set()
    for block in root.modules():
        wrapper = getattr(block, 'token_embedding', None)
        if (type(wrapper).__module__ != 'backend.text_processing.sd_engine'
                or type(wrapper).__name__ != 'CLIPEmbeddingForTextualInversion'):
            continue
        token = wrapper.wrapped
        position = block.position_embedding
        with torch.inference_mode(False), torch.no_grad():
            for embedding in (token, position):
                p = embedding.weight
                if type(p) is not torch.nn.Parameter or p.device.type != 'cpu':
                    raise RuntimeError('Unexpected CLIP embedding storage during AIMDO preparation')
                before = aligned(p.numel()*p.element_size())
                logical=getattr(embedding,'_forge_aimdo_logical_dtype',{}).get('weight',p.dtype)
                if logical != torch.float32 or p.dtype != torch.float32:
                    converted=p.to(logical).to(torch.float32)
                    embedding.weight = canonical_parameter(torch.nn.Parameter(converted,requires_grad=p.requires_grad))
                if hasattr(embedding,'_forge_aimdo_logical_dtype'):
                    embedding._forge_aimdo_logical_dtype['weight']=torch.float32
                embedding.weight = canonical_parameter(embedding.weight)
                added += aligned(embedding.weight.nbytes) - before
            wrapper.weight = token.weight
            aliases.add(wrapper)
    return added, aliases
