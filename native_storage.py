"""AIMDO ModelMMAP storage and deferred assignment bridge for Forge.
GPL-3.0-or-later. Inspired by ComfyUI comfy/utils.py and ModelPatcherDynamic.
Only immutable, ordinary floating-point managed parameters use native views.
Forge's state-dict conversions run on its regular writable/COW source tensors.
"""
import ctypes
import weakref
import warnings
import torch
from _forge_aimdo_filebacking import provenance, packed_provenance, attach

MIB=1024**2
DIRTY=weakref.WeakSet()


def native_view(source,packed=False):
    info=packed_provenance(source) if packed else provenance(source)
    if info is None:
        return None
    info.owner.check()
    base=info.owner.mapping.get()
    if not base:
        raise RuntimeError('ModelMMAP returned a null address')
    # ModelMMAP's read-only mapping must not be used by a mutating operation.
    # Retain owner on storage before returning, just as ComfyUI does.
    raw=memoryview((ctypes.c_uint8*info.size).from_address(base+info.offset))
    with torch.inference_mode(False),torch.no_grad(),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The given buffer is not writable')
        t=torch.frombuffer(raw,dtype=info.dtype).view(info.shape)
        if not attach(t,info.owner,(info.offset,info.size,info.dtype,info.shape)):
            raise RuntimeError('Failed to preserve ModelMMAP provenance')
        t.untyped_storage()._forge_aimdo_native_mapping=True
    return t


def mark_dirty(t):
    storage=t.untyped_storage()
    if getattr(storage,'_forge_aimdo_native_mapping',False):
        info=provenance(t)
        if info is not None:DIRTY.add(info.owner)


def bounce_dirty(owners=None):
    # Caller MUST synchronize CUDA and all transfer streams first. No other
    # thread may be touching mapped model weights while these views are remapped.
    count=0
    for owner in list(DIRTY):
        if owners is not None and owner not in owners:
            continue
        if not owner.mapping.bounce():
            raise RuntimeError('AIMDO ModelMMAP bounce failed; restart Forge')
        DIRTY.discard(owner)
        count+=1
    return count


def load_with_model_mode(original,model,sd,*args,**kwargs):
    # Forge constructs parameters under inference_mode. Its mixed-precision
    # loader may copy into already allocated parameters (assign=False).
    # Do not disable inference mode around those writes. Keep the caller's
    # mode, or enable it when the destination contains inference tensors.
    inference = torch.is_inference_mode_enabled() or any(
        t.is_inference() for t in model.parameters()
    ) or any(t.is_inference() for t in model.buffers())
    with torch.inference_mode(inference),torch.no_grad():
        return original(model,sd,*args,**kwargs)


def assignment_bridge(original,classes,quantized_assign=None):
    def load(model,sd,*args,**kwargs):
        # Bypass native CPU dtype conversion ONLY for weights that the AIMDO
        # runtime knows how to cast on demand. Leave other operators unchanged.
        if not isinstance(sd,dict):return load_with_model_mode(original,model,sd,*args,**kwargs)
        # Forge must parse quantization metadata and build the actual CK layout.
        # Do that before replacing eligible physical components with immutable
        # ModelMMAP views. Forge's writes must use its inference context;
        # the file-view attachment step can use ordinary versioned tensors.
        if any(k.endswith(('.comfy_quant','.qweight')) for k in sd):
            result=load_with_model_mode(original,model,sd,*args,**kwargs)
            if quantized_assign is not None:
                with torch.inference_mode(False),torch.no_grad():
                    quantized_assign(model)
            return result
        work=None; count=stored=avoided=0
        for prefix,layer in model.named_modules():
            if type(layer) not in classes:continue
            params=dict(layer.named_parameters(recurse=False))
            if 'weight' not in params or not set(params)<= {'weight','bias'}:continue
            if sum(p.numel()*p.element_size() for p in params.values())<=16*1024:continue
            # Both weight and bias must remain ordinary supported parameters.
            candidates={}
            for name,p in params.items():
                key=(prefix+'.' if prefix else '')+name
                t=sd.get(key)
                if (not isinstance(t,torch.Tensor) or type(p) is not torch.nn.Parameter
                    or p.dtype not in (torch.float16,torch.bfloat16,torch.float32)
                    or t.dtype not in (torch.float16,torch.bfloat16,torch.float32)
                    or tuple(t.shape)!=tuple(p.shape) or provenance(t) is None):break
                candidates[name]=(key,p,t)
            if len(candidates)!=len(params):continue
            if work is None:work=dict(sd)
            logical={}
            for name,(key,p,t) in candidates.items():
                logical[name]=p.dtype
                view=native_view(t)
                # Forge's original state_dict helper uses assign=True when any
                # param is meta and casts entries to the target param dtype.
                # Match source dtype here; computation dtype is stored separately.
                with torch.inference_mode(False),torch.no_grad():
                    layer._parameters[name]=torch.nn.Parameter(torch.empty(p.shape,device='meta',dtype=t.dtype),requires_grad=False)
                work[key]=view
                count+=1;stored+=t.numel()*t.element_size()
                if p.dtype!=t.dtype:avoided+=p.numel()*p.element_size()
            layer._forge_aimdo_logical_dtype=logical
        if work is None:return load_with_model_mode(original,model,sd,*args,**kwargs)
        result=load_with_model_mode(original,model,work,*args,**kwargs)
        print(f'[Forge Dynamic VRAM] Native ModelMMAP assignment: {type(model).__name__}; {count} tensors, {stored/MIB:.1f} MiB; eager dtype copies avoided={avoided/MIB:.1f} MiB')
        return result
    return load


def compute_dtype(weight,logical,requested):
    if weight is None:return None
    if logical is not None and weight.dtype!=logical:weight=weight.to(logical)
    if requested is not None and weight.dtype!=requested:weight=weight.to(requested)
    return weight


def vae_dtype_bridge(original,classes):
    def init(self,model=None,*args,**kwargs):
        if model is None:return original(self,model,*args,**kwargs)
        old_to=model.to
        had_instance_to='to' in model.__dict__
        instance_to=model.__dict__.get('to')
        def to(*a,**kw):
            if len(a)!=1 or not isinstance(a[0],torch.dtype) or kw:
                return old_to(*a,**kw)
            saved=[]
            try:
                for layer in model.modules():
                    if type(layer) not in classes:continue
                    logical=getattr(layer,'_forge_aimdo_logical_dtype',None)
                    if not logical:continue
                    for name in tuple(logical):
                        param=layer._parameters.get(name)
                        if param is None or provenance(param) is None:continue
                        if param.device.type!='cpu':continue
                        saved.append((layer,name,param,logical,logical[name]))
                        layer._parameters[name]=None
                result=old_to(*a,**kw)
                for layer,name,param,logical,previous in saved:logical[name]=a[0]
                return result
            finally:
                for layer,name,param,logical,previous in saved:layer._parameters[name]=param
        # No global monkeypatch of torch.nn.Module.to.
        model.to=to
        try:return original(self,model,*args,**kwargs)
        finally:
            if had_instance_to:model.to=instance_to
            else:del model.to
    return init
