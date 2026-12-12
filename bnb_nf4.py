"""Experimental bitsandbytes prequantized NF4 storage adapter for AIMDO."""
import copy
import weakref
import torch

def is_bnb(layer, ops):
    cls = getattr(ops, 'ForgeParams4bit', None)
    operators = getattr(ops, 'ForgeOperationsBNB4bits', None)
    return cls is not None and operators is not None and type(layer) is operators.Linear and type(getattr(layer, 'weight', None)) is cls

def plain_cpu_tensor(t):
    if not isinstance(t, torch.Tensor) or t.device.type != 'cpu' or not t.is_contiguous() or not t.numel():
        raise ValueError('NF4 components must be nonempty contiguous CPU tensors')
    # Preserve bytes and backing storage, without invoking Params4bit.to.
    with torch.inference_mode(False), torch.no_grad():
        return torch.empty(0, dtype=t.dtype, device='cpu').set_(
            t.untyped_storage(), t.storage_offset(), t.shape, t.stride())

def bnb_components(weight):
    state = getattr(weight, 'quant_state', None)
    if not getattr(weight, 'bnb_quantized', False) or state is None or weight.dtype != torch.uint8 or state.quant_type != 'nf4':
        raise ValueError('only prequantized uint8 bitsandbytes NF4 supported')
    if weight.requires_grad:
        raise ValueError('NF4 inference only')
    if state.shape is None or len(state.shape) != 2 or state.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError('unsupported NF4 logical shape or dtype')
    if weight.numel()*2 < state.shape[0]*state.shape[1]:
        raise ValueError('incomplete packed NF4 weight')
    result = {'weight': plain_cpu_tensor(weight), 'bnb:absmax': plain_cpu_tensor(state.absmax),
              'bnb:code': plain_cpu_tensor(state.code)}
    if state.nested:
        if state.state2 is None or state.state2.nested:
            raise ValueError('unsupported nested NF4 state')
        result.update({'bnb:offset':plain_cpu_tensor(state.offset),
                       'bnb:absmax2':plain_cpu_tensor(state.state2.absmax),
                       'bnb:code2':plain_cpu_tensor(state.state2.code)})
    return result

def rebuild_state(original, parts):
    state = copy.copy(original)
    state.absmax = parts['bnb:absmax']
    state.code = parts['bnb:code']
    if original.nested:
        state.offset = parts['bnb:offset']
        state.state2 = copy.copy(original.state2)
        state.state2.absmax = parts['bnb:absmax2']
        state.state2.code = parts['bnb:code2']
    return state

def install_forward(layer, ops):
    import bitsandbytes as bnb
    ref = weakref.ref(layer)
    had = 'forward' in layer.__dict__
    previous = layer.__dict__.get('forward')
    def forward(x):
        target = ref()
        if target is None:
            raise RuntimeError('NF4 layer released')
        packed, bias, lease = ops.weights_manual_cast(target, x, skip_weight_dtype=True)
        with ops.main_stream_worker(packed, bias, lease):
            weight, state = packed
            return bnb.matmul_4bit(x, weight.t(), bias=bias, quant_state=state).to(x)
    layer.forward = forward
    def restore():
        target = ref()
        if target is not None and target.__dict__.get('forward') is forward:
            if had:
                target.forward = previous
            else:
                del target.forward
    return restore
