"""Independent experimental AIMDO VBAR manager for ordinary Forge inference layers.
GPL-3.0-or-later. No copied ComfyUI model patcher or allocator implementation.
"""
import contextlib
from _forge_aimdo_pending import PendingPins
from _forge_aimdo_grouped import GroupedPins
from _forge_aimdo_weights import prepare_clip_embeddings, canonical_parameter, layout, move_fixed_to_cpu, install_embedding_bridge
import gc
from _forge_aimdo_transfer import TransferRing
from _forge_aimdo_filebacking import loader as file_loader, provenance, copy_file
from _forge_aimdo_dynamic_pins import DynamicPins
from _forge_aimdo_lowvram_patch import LowVramPatch
from _forge_aimdo_combined import install_groups, install_block_queues
from _forge_aimdo_native_storage import DIRTY, assignment_bridge, compute_dtype, bounce_dirty, mark_dirty, native_view, vae_dtype_bridge
import weakref
import logging
import os
import time
import torch
import comfy_aimdo.torch as aimtorch
from comfy_aimdo.model_vbar import ModelVBAR, vbar_fault, vbar_unpin, vbar_signature_compare
from backend import memory_management as mm, operations as ops
from backend.patcher.base import ModelPatcher
from backend.quant_ops import QuantizedTensor
from _forge_aimdo_quantized import components, normalize, rebuild, eligible_layer
from _forge_aimdo_bnb_nf4 import is_bnb, bnb_components, rebuild_state, install_forward as install_bnb_forward

LOG = logging.getLogger('Forge Dynamic VRAM')
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Raw FP8 parameters are not QuantizedTensor wrappers. Only verified Forge
# operators may page them and perform the original compute-time cast.
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
STATES = weakref.WeakKeyDictionary()
LAYERS = weakref.WeakKeyDictionary()
MANAGED_CLASSES = ()
ACTIVE_ROOTS = weakref.WeakSet()
MIB = 1024**2
DEVICE = None
INSTALLED = False
TRANSFER = None
PIN_CACHE = None
FILE_READS = 0
PACKED_READY = False
RAW_FP8_READY = set()
FP8_PACKED_FAILED = set()
def record_event(stream):
    event = torch.cuda.Event(enable_timing=False)
    event.record(stream)
    return event

PENDING = GroupedPins(vbar_unpin, record_event)


def aligned(n):
    return (n + 511) & ~511


def probe(device):
    v = ModelVBAR(32*MIB, device.index if device.index is not None else torch.cuda.current_device())
    a = v.alloc(4096)
    v.prioritize()
    sig = vbar_fault(a)
    if sig is None:
        raise RuntimeError('[Forge Dynamic VRAM] VBAR probe could not fault a page. Disable experiment and restart.')
    try:
        target = aimtorch.aimdo_to_tensor(a, device).view(torch.float32)
        target.fill_(2)
        if float(target.sum().item()) != 2048.0:
            raise RuntimeError('AIMDO numerical probe failed')
        torch.cuda.synchronize(device)
        del target
    finally:
        vbar_unpin(a)
    v.free_memory(1 << 60)
    del a, v
    torch.cuda.empty_cache()
    print('[Forge Dynamic VRAM] Real VBAR allocation / numerical probe: PASS')
    # Exercise the actual allocator + asynchronous pin lifetime before hooking
    # Forge. Check a kernel result, not just successful API calls.
    v = ModelVBAR(64*MIB, device.index if device.index is not None else torch.cuda.current_device())
    a = v.alloc(4096)
    q = PendingPins(vbar_unpin)
    v.prioritize()
    if vbar_fault(a) is None:
        raise RuntimeError('AIMDO event probe: fault failed')
    try:
        w = aimtorch.aimdo_to_tensor(a,device).view(torch.float32).view(32,32)
        w.fill_(2)
        x = torch.ones((1,32),device=device)
        y = torch.nn.functional.linear(x,w)
        event = torch.cuda.Event(enable_timing=False)
        event.record(torch.cuda.current_stream(device))
        q.append(event,[a],(w,x,y))
    except BaseException:
        torch.cuda.synchronize(device)
        vbar_unpin(a)
        raise
    q.drain()
    if not bool(torch.all(y == 64).item()):
        raise RuntimeError('AIMDO event probe: incorrect Linear result')
    del w,x,y,event
    v.free_memory(1<<60)
    del a,v
    torch.cuda.empty_cache()
    print('[Forge Dynamic VRAM] Deferred unpin / Linear probe: PASS')
    # Exercise aligned gathered weight/bias views and multi-layer event leases.
    v = ModelVBAR(64*MIB, device.index if device.index is not None else torch.cuda.current_device())
    v.prioritize()
    q = GroupedPins(vbar_unpin, record_event, max_layers=2)
    results = []
    for i in range(2):
        a = v.alloc(4608)
        q.prepare(torch.cuda.current_stream(device), a)
        if vbar_fault(a) is None:
            q.drain()
            raise RuntimeError('AIMDO grouped probe: fault failed')
        raw = w = b = x = y = None
        try:
            raw = aimtorch.aimdo_to_tensor(a,device)
            w = raw.narrow(0,0,4096).view(torch.float32).view(32,32)
            b = raw.narrow(0,4096,128).view(torch.float32)
            w.fill_(2); b.fill_(i+1)
            x = torch.ones((1,32),device=device)
            y = torch.nn.functional.linear(x,w,b)
            results.append(y)
        finally:
            q.append(a,(raw,w,b,x,y))
    q.drain()
    if q.events != 1 or any(not bool(torch.all(y == 65+i).item()) for i,y in enumerate(results)):
        raise RuntimeError('AIMDO grouped numerical probe failed')
    del raw,w,b,x,y,results,q
    v.free_memory(1<<60)
    del a,v
    torch.cuda.empty_cache()
    print('[Forge Dynamic VRAM] Gathered weight/bias + grouped event probe: PASS')
    ring=TransferRing(device)
    try:
        sources={'weight':torch.nn.Parameter(torch.ones((32,32)),requires_grad=False),
                 'bias':torch.nn.Parameter(torch.ones(32),requires_grad=False)}
        geometry,size=layout(sources.items())
        slot=ring.stage(1,geometry,size,sources)
        if slot is None:raise RuntimeError('AIMDO transfer probe: buffer allocation failed')
        w,b=slot.consume(geometry,(torch.float32,torch.float32))
        try:y=torch.nn.functional.linear(torch.ones((1,32),device=device),w,b)
        finally:slot.finish()
        if not bool(torch.all(y==33).item()):raise RuntimeError('AIMDO transfer probe: incorrect result')
        del w,b,y
    finally:ring.close()
    print('[Forge Dynamic VRAM] HostBuffer / VRAMBuffer async transfer probe: PASS')
    # Verify both direct native file -> GPU and host cache -> GPU transfers
    # with a real safetensors file before patching any Forge loader.
    import tempfile
    from pathlib import Path
    from safetensors.torch import save_file, load_file
    with tempfile.TemporaryDirectory() as tmp:
        path=str(Path(tmp)/'aimdo_probe.safetensors')
        expected=torch.arange(1024,dtype=torch.float32).reshape(32,32)
        save_file({'weight':expected},path)
        source=file_loader(load_file)(path)['weight']
        if provenance(source) is None:raise RuntimeError('AIMDO file provenance probe failed')
        dest=torch.empty_like(source,device=device)
        if not copy_file(source,dest) or not torch.equal(dest.cpu(),expected):
            raise RuntimeError('AIMDO native file reader numerical probe failed')
        cache=DynamicPins()
        probe_root=torch.nn.Module()
        cache.bind(probe_root,device,[1],source.nbytes)
        ring=TransferRing(device,cache)
        try:
            sources={'weight':source};geometry,size=layout(sources.items())
            slot=ring.stage(1,geometry,size,sources)
            if slot is None:raise RuntimeError('AIMDO file-backed transfer allocation failed')
            w,_=slot.consume(geometry,(None,None))
            try:
                if not torch.equal(w.cpu(),expected):raise RuntimeError('AIMDO cached file reader numerical probe failed')
            finally:slot.finish()
            del w
            # Exercise the new resident fill on actual VBAR pages, first
            # from native file storage and then from the existing pinned cache.
            v=ModelVBAR(32*MIB,device.index if device.index is not None else torch.cuda.current_device())
            v.prioritize();a=v.alloc(size)
            if vbar_fault(a) is None:raise RuntimeError('AIMDO resident fill probe: fault failed')
            try:
                raw=aimtorch.aimdo_to_tensor(a,device)
                views={n:raw.narrow(0,off,nbytes).view(dt).view(shape) for n,(off,nbytes,dt,shape) in geometry.items()}
                ring.copy_resident(2,geometry,sources,views,['weight'],{'weight'})
                if not torch.equal(views['weight'].cpu(),expected) or ring.resident_file_reads!=1:
                    raise RuntimeError('AIMDO resident native file fill mismatch')
                views['weight'].zero_()
                ring.copy_resident(1,geometry,sources,views,['weight'],set())
                if not torch.equal(views['weight'].cpu(),expected) or ring.resident_cache_hits!=1:
                    raise RuntimeError('AIMDO resident pinned fill mismatch')
                del views,raw
            finally:
                torch.cuda.synchronize(device)
                vbar_unpin(a)
                v.free_memory(1<<60)
            del a,v
        finally:
            ring.close();cache.release(probe_root,device)
        from comfy_aimdo.host_buffer import cleanup_file_reader
        cleanup_file_reader()
        mapped=native_view(source)
        if mapped is None or provenance(mapped) is None or not torch.equal(mapped,expected):
            raise RuntimeError('Native ModelMMAP tensor probe failed')
        converted=compute_dtype(mapped.to(device),torch.float16,torch.float32)
        if not torch.equal(converted.cpu(),expected.half().float()):
            raise RuntimeError('Deferred dtype conversion probe failed')
        torch.cuda.synchronize(device)
        del mapped,converted,sources,source,dest
    print('[Forge Dynamic VRAM] ModelMMAP / deferred GPU dtype / file-slice transfer probe: PASS')
    print('[Forge Dynamic VRAM] Resident VBAR file / pinned cache numerical probe: PASS')
    # Real CUDA verification for the device bridge and selective retirement.
    # The earlier VBAR probes verify actual mapped-weight operations separately.
    with torch.inference_mode():
        expected = torch.arange(32,dtype=torch.float32).reshape(8,4)
        embedding = torch.nn.Embedding(8,4,device=device,dtype=torch.float32)
        embedding.weight.copy_(expected)
        original_weight = embedding.weight
        indices = torch.tensor([1,3,7],dtype=torch.long)
        restore = install_embedding_bridge(embedding,device)
        try:
            result = embedding(indices)
            if result.device.type != 'cpu' or not torch.equal(result,expected[indices]):
                raise RuntimeError('AIMDO CPU embedding index bridge numerical probe failed')
            if embedding.weight is not original_weight:
                raise RuntimeError('AIMDO embedding bridge changed weight storage')
        finally:
            restore()
        if move_fixed_to_cpu(embedding)!=1 or embedding.weight.is_inference() or not torch.equal(embedding.weight,expected):
            raise RuntimeError('AIMDO selective fixed-tensor retirement probe failed')
        del embedding,original_weight,result,indices,expected
    torch.cuda.empty_cache()
    print('[Forge Dynamic VRAM] CPU embedding indices / selective retirement numerical probe: PASS')


def packed_probe(device):
    """Run actual Comfy-Kitchen packed reconstruction and VBAR numerical test."""
    global PACKED_READY, DEVICE
    from types import SimpleNamespace
    from backend.quant_ops import TensorWiseINT8Layout
    previous_device=DEVICE
    DEVICE=device
    v=None;alloc=None
    try:
        with torch.inference_mode(False),torch.no_grad():
            q=torch.full((32,32),2,dtype=torch.int8)
            params=TensorWiseINT8Layout.Params(scale=torch.tensor(0.5,dtype=torch.float32),orig_dtype=torch.bfloat16,orig_shape=(32,32))
            weight=QuantizedTensor(q,'TensorWiseINT8Layout',params)
            layer=torch.nn.Module();layer.weight=weight;layer.bias=None
            source=components(weight);geometry,size=layout(source.items())
            v=ModelVBAR(32*MIB,device.index if device.index is not None else torch.cuda.current_device());v.prioritize()
            alloc=v.alloc(size)
            entry={'alloc':alloc,'geometry':geometry,'quant':True,'source':source,'signature':None,'versions':{},'views':{},'original':weight,'original_bias':None}
            state=SimpleNamespace(layers={layer:(False,entry)},hits=0,misses=0,fallback=0)
            for i in range(2):
                pinned=[]
                try:
                    w,b=fetch_packed(state,layer,(torch.bfloat16,None),pinned)
                    y=torch.nn.functional.linear(torch.ones((1,32),device=device,dtype=torch.bfloat16),w.dequantize(),b)
                    if not torch.allclose(y.float(),torch.full_like(y.float(),32.0)) or not pinned:
                        raise RuntimeError('packed VBAR numerical mismatch or no VBAR allocation')
                finally:
                    torch.cuda.synchronize(device)
                    for a in pinned:vbar_unpin(a)
            if state.hits!=1 or state.misses!=1:raise RuntimeError('packed cache probe failed')
            del w,b,y
            entry['views'].clear()
            # Exercise the actual packed fallback buffer independent of VBAR
            # availability, including raw data AND scales in a single gather.
            ring=TransferRing(device)
            try:
                slot=ring.stage(1,geometry,size,source)
                if slot is None:raise RuntimeError('packed gathered transfer allocation failed')
                parts=slot.consume_parts(geometry)
                try:
                    w=rebuild(weight,parts,QuantizedTensor)
                    y=torch.nn.functional.linear(torch.ones((1,32),device=device,dtype=torch.bfloat16),w.dequantize())
                    if not torch.allclose(y.float(),torch.full_like(y.float(),32.0)):
                        raise RuntimeError('packed gathered transfer mismatch')
                finally:slot.finish()
                del w,y,parts
            finally:ring.close()
        PACKED_READY=True
        print('[Forge Dynamic VRAM] Packed gathered async transfer numerical probe: PASS')
        print('[Forge Dynamic VRAM] Packed INT8 + scale VBAR numerical probe: PASS')
    except (RuntimeError,ValueError,TypeError,AttributeError,MemoryError) as exc:
        PACKED_READY=False
        print('[Forge Dynamic VRAM] Packed INT8 probe FAILED; packed models disabled: '+str(exc))
    finally:
        if v is not None:
            torch.cuda.synchronize(device)
            v.free_memory(1<<60)
        DEVICE=previous_device
        torch.cuda.empty_cache()


def fp8_probe(device):
    """Independent actual CUDA FP8 probes; do not disable INT8 on FP8 failure."""
    global DEVICE
    from types import SimpleNamespace
    from backend.quant_ops import get_layout_class
    previous_device=DEVICE
    DEVICE=device
    RAW_FP8_READY.clear()
    FP8_PACKED_FAILED.clear()
    try:
        for dt,kind in zip(FP8_DTYPES,('TensorCoreFP8E4M3Layout','TensorCoreFP8E5M2Layout')):
            for packed in (False,True):
                if packed and not PACKED_READY:continue
                v=entry=w=b=y=layer=state=matrix=None
                pinned=[]
                try:
                    with torch.inference_mode(False),torch.no_grad():
                        raw=torch.full((32,32),2.,dtype=torch.float32).to(dt)
                        if packed:
                            params=get_layout_class(kind).Params(scale=torch.tensor(.5),orig_dtype=torch.bfloat16,orig_shape=(32,32))
                            weight=QuantizedTensor(raw,kind,params)
                            source=components(weight)
                        else:
                            weight=torch.nn.Parameter(raw,requires_grad=False)
                            source={'weight':weight}
                        geometry,size=layout(source.items())
                        v=ModelVBAR(32*MIB,device.index if device.index is not None else torch.cuda.current_device())
                        v.prioritize();alloc=v.alloc(size)
                        layer=torch.nn.Module();layer.weight=weight;layer.bias=None
                        entry={'alloc':alloc,'geometry':geometry,'quant':packed,'source':source,'signature':None,'versions':{},'views':{},'original':weight,'original_bias':None}
                        state=SimpleNamespace(layers={layer:(False,entry)},hits=0,misses=0,fallback=0)
                        if packed:
                            w,b=fetch_packed(state,layer,(torch.bfloat16,None),pinned)
                            matrix=w.dequantize()
                        else:
                            w,b=fetch_group(state,layer,(torch.bfloat16,None),pinned)
                            matrix=w
                        y=torch.nn.functional.linear(torch.ones((1,32),device=device,dtype=torch.bfloat16),matrix,b)
                        if not pinned or not torch.allclose(y.float(),torch.full_like(y.float(),32. if packed else 64.)):
                            raise RuntimeError('FP8 VBAR numerical mismatch')
                        del matrix
                    if not packed:RAW_FP8_READY.add(dt)
                    print(f'[Forge Dynamic VRAM] {kind if packed else dt} {"packed" if packed else "raw"} VBAR numerical probe: PASS')
                except (RuntimeError,ValueError,TypeError,AttributeError,MemoryError,KeyError) as exc:
                    if packed:FP8_PACKED_FAILED.add(kind)
                    print(f'[Forge Dynamic VRAM] {kind if packed else dt} FP8 probe FAILED: {exc}')
                finally:
                    if v is not None:
                        torch.cuda.synchronize(device)
                        for a in pinned:vbar_unpin(a)
                        w=b=y=state=layer=matrix=None
                        if entry is not None:entry['views'].clear()
                        v.free_memory(1<<60)
                        v=None
                    torch.cuda.empty_cache()
    finally:DEVICE=previous_device


def plan(patcher):
    """Strict eligibility for supported float and packed operators."""
    if 'Nunchaku' in type(patcher).__name__:
        return None, 'Nunchaku patcher unsupported'
    if patcher.load_device != DEVICE or patcher.offload_device.type != 'cpu':
        return None, 'device/offload configuration'
    if patcher.object_patches or patcher.backup:
        return None, 'object patches or native backups present'
    if patcher.weight_wrapper_patches:
        from backend.patcher.base import OnlineLoRAPatch
        if any(type(f) is not OnlineLoRAPatch for wrappers in patcher.weight_wrapper_patches.values() for f in wrappers):
            return None, 'unsupported online weight wrapper'
    if getattr(patcher, 'controlnet_linked_list', None) or getattr(patcher, 'extra_model_patchers_during_sampling', None):
        return None, 'ControlNet or additional model patchers present'
    root = patcher.model
    if root in STATES and STATES[root].uuid == patcher.patches_uuid:
        return STATES[root].spec(), ""
    if getattr(root,'model_lowvram',False) and root not in STATES:
        return None, 'already loaded using native low VRAM path'
    layers = []
    staged = 0
    fixed = 0
    requested=set(patcher.patches)|set(patcher.weight_wrapper_patches)
    supported_patches=set()
    for prefix,layer in root.named_modules():
        params = dict(layer.named_parameters(recurse=False))
        if (type(layer).__module__=='backend.text_processing.sd_engine' and
                type(layer).__name__=='CLIPEmbeddingForTextualInversion' and layer.weight is layer.wrapped.weight):
            params.pop('weight',None)
        if getattr(layer,'weight_function',[]) or getattr(layer,'bias_function',[]):
            return None, 'weight wrappers present'
        if is_bnb(layer,ops):
            if not set(params)<= {'weight','bias'} or 'weight' not in params:
                return None,f'{prefix}: unsupported NF4 parameters'
            names={(prefix+'.' if prefix else '')+n for n in params}
            if requested.intersection(names):
                return None,f'{prefix}: NF4 LoRA not supported in this first test'
            try:
                parts=bnb_components(params['weight'])
                if 'bias' in params:
                    b=params['bias']
                    if type(b) is not torch.nn.Parameter or b.device.type!='cpu' or b.dtype not in DTYPES or not b.is_contiguous():
                        raise ValueError('unsupported NF4 bias')
                    parts['bias']=b
            except (ValueError,TypeError,AttributeError) as exc:
                return None,f'{prefix}: {exc}'
            layers.append((layer,tuple(params)))
            staged+=layout(parts.items())[1]
            fixed+=sum(b.numel()*b.element_size() for b in layer.buffers(recurse=False))
            continue
        quant=isinstance(params.get('weight'),QuantizedTensor)
        eligible = eligible_layer(layer,MANAGED_CLASSES) and set(params) <= {'weight','bias','input_scale'} and 'weight' in params
        if quant:
            if not PACKED_READY:return None,'packed CUDA probe did not pass'
            if params['weight']._layout_cls in FP8_PACKED_FAILED:return None,f'{prefix}.weight: FP8 packed CUDA probe did not pass'
            if not eligible:return None,f'unsupported quantized operator {prefix or "<root>"} ({type(layer).__name__})'
            try:parts=components(params['weight'])
            except (ValueError,TypeError,AttributeError) as exc:return None,f'{prefix}.weight: {exc}'
            if 'bias' in params:parts['bias']=params['bias']
            if 'input_scale' in params and params['input_scale'].numel()*params['input_scale'].element_size()>16*1024:return None,'large input_scale'
            if any(type(t) not in (torch.Tensor,torch.nn.Parameter) or not t.is_contiguous() or t.device.type!='cpu' for t in parts.values()):return None,'unsupported packed tensor components'
            layers.append((layer,('weight','bias') if 'bias' in params else ('weight',)))
            staged+=layout(parts.items())[1]
            if isinstance(layer,(torch.nn.Linear,torch.nn.Embedding)) or type(layer).__name__=='Linear':
                supported_patches.update((prefix+'.' if prefix else '')+n for n in ('weight','bias') if n in params)
            if 'input_scale' in params:fixed+=params['input_scale'].numel()*params['input_scale'].element_size()
            fixed+=sum(b.numel()*b.element_size() for b in layer.buffers(recurse=False))
            continue
        raw_fp8 = False
        eligible=eligible and set(params)<= {'weight','bias'}
        for name,p in params.items():
            raw = p.dtype in FP8_DTYPES
            if (isinstance(p,QuantizedTensor) or type(p) is not torch.nn.Parameter
                    or getattr(p,'gguf_cls',None) is not None
                    or p.device.type not in ('cpu','cuda')
                    or (p.dtype not in DTYPES and not (raw and p.dtype in RAW_FP8_READY and eligible and p.is_contiguous() and p.numel()>0))):
                detail=f'{prefix+"." if prefix else ""}{name}: {type(layer).__name__}/{type(p).__name__}, dtype={p.dtype}, device={p.device}, shape={tuple(p.shape)}'
                if raw and p.dtype not in RAW_FP8_READY:detail+='; raw FP8 CUDA probe did not pass'
                return None, 'quantized or unsupported parameter '+detail
            raw_fp8 |= raw
        if getattr(layer,'layout_type',None) is not None:return None,f'{prefix}: quantized operator without supported packed weight'
        names={(prefix+'.' if prefix else '')+n for n in params}
        pageable_size=sum(p.numel()*p.element_size() for p in params.values()) > 16*1024
        if eligible and all(p.is_contiguous() and p.numel() > 0 for p in params.values()) and (raw_fp8 or requested.intersection(names) or pageable_size):
            # Keep raw FP8 bytes on CPU/VBAR, cast with the original requested
            # compute dtype. Even small FP8 norm weights need manual casting.
            layers.append((layer, tuple(params.keys())))
            staged += sum(aligned(p.numel()*p.element_size()) for p in params.values())
            if not raw_fp8:
                supported_patches.update(names)
        elif raw_fp8:
            return None,f'{prefix}: FP8 weight group is not pageable'
        else:
            fixed += sum(p.numel()*p.element_size() for p in params.values())
        fixed += sum(b.numel()*b.element_size() for b in layer.buffers(recurse=False))
    rejected=sorted(requested-supported_patches)
    if rejected:
        details=[]
        for key in rejected[:12]:
            path,_,name=key.rpartition('.')
            try:
                owner=root.get_submodule(path)
                param=getattr(owner,name,None)
                detail=f'{type(owner).__name__}, {param.dtype}, {tuple(param.shape)}' if isinstance(param,torch.Tensor) else 'missing parameter'
            except AttributeError:
                detail='missing module'
            modes=[]
            if key in patcher.patches:modes.append('offline')
            if key in patcher.weight_wrapper_patches:modes.append('online')
            details.append(f'{key} ({"/".join(modes)}, {detail})')
        if len(rejected)>len(details):
            details.append(f'... and {len(rejected)-len(details)} more')
        return None,f'unsupported LoRA targets ({len(rejected)}): '+', '.join(details)
    # Non-Linear operators are still normally resident: do not try large fixed allocations.
    if fixed > min(1024*MIB, mm.get_total_memory(DEVICE)*0.20):
        return None, 'too much resident memory in unsupported/non-pageable operators'
    return (layers, staged, fixed), ''


class OfflineConvRot:
    """The packed patch lives in the same faulted region as the base weight."""
    def __init__(self,patch):
        from backend.patcher.lora import string_to_seed
        self.patch=patch
        self.seed=string_to_seed(patch.key)
        self.valid=False
        self.merges=0

    def apply(self,layer,base,destination=None):
        from backend.patcher.lora import merge_lora_to_weight
        temp=mm.cast_to_device(base,DEVICE,mm.lora_compute_dtype(DEVICE),copy=True)
        dense=layer.convert_weight(temp,inplace=True)
        merged=merge_lora_to_weight(self.patch.values,dense,self.patch.key)
        if merged.shape!=layer.weight.shape:
            raise RuntimeError(f'Shape-changing ConvRot LoRA unsupported: {self.patch.key}')
        packed=layer.set_weight(merged,seed=self.seed,return_weight=True)
        self.merges+=1
        if destination is None:
            return packed
        # CK's scalar metadata and every physical field must fit the original VBAR layout.
        attrs,ctx=packed.__tensor_flatten__()
        if (attrs,ctx)!=destination.__tensor_flatten__():
            raise RuntimeError(f'Offline ConvRot changed layout for {self.patch.key}')
        for attr in attrs:
            src=getattr(packed,attr)
            dst=getattr(destination,attr)
            if src.dtype!=dst.dtype or src.shape!=dst.shape:
                raise RuntimeError(f'Offline ConvRot changed {self.patch.key}/{attr} geometry')
        for attr in attrs:
            getattr(destination,attr).copy_(getattr(packed,attr))
        self.valid=True
        return destination


def prepare_offline_convrot(state):
    targets=[(layer,e) for layer,(_,e) in state.layers.items() if e['offline'] is not None]
    if not targets:
        return
    start=time.perf_counter()
    stream=torch.cuda.current_stream(DEVICE)
    prepared=0
    for layer,entry in targets:
        alloc=entry['alloc']
        PENDING.prepare(stream,alloc)
        sig=vbar_fault(alloc)
        if sig is None:
            continue
        try:
            raw=aimtorch.aimdo_to_tensor(alloc,DEVICE)
            views=entry['views']
            for name,(offset,size,dtype,shape) in entry['geometry'].items():
                views[name]=raw.narrow(0,offset,size).view(dtype).view(shape)
            dest=rebuild(layer.weight,views,QuantizedTensor)
            entry['offline'].apply(layer,layer.weight,dest)
            if 'bias' in views:
                views['bias'].copy_(layer.bias)
            for name,tensor in entry['source'].items():
                entry['versions'][name]=(weakref.ref(tensor),tensor._version)
                mark_dirty(tensor)
            entry['signature']=sig
            prepared+=1
        finally:
            PENDING.append(alloc,(layer,))
    PENDING.drain()
    print(f'[Forge Dynamic VRAM] Offline ConvRot: {prepared}/{len(targets)} packed weights prepared in VBAR in {time.perf_counter()-start:.3f}s')


def dense_patch_version(values):
    """Track ordinary Forge LoRA factors without retaining their device copies."""
    from modules_forge.packages.comfy.weight_adapter.lora import LoRAAdapter
    versions=[]
    for strength,adapter,model_strength,offset,function in values:
        if type(adapter) is not LoRAAdapter or model_strength!=1 or offset is not None or function is not None:
            return None
        up,down,alpha,mid,dora,reshape=adapter.weights
        if (mid is not None or dora is not None or reshape is not None
                or up.ndim!=2 or down.ndim!=2 or up.is_inference() or down.is_inference()
                or up.device.type!='cpu' or down.device.type!='cpu'
                or not isinstance(alpha,(float,int,type(None)))):
            return None
        versions.append((strength,alpha,id(up),up._version,id(down),down._version))
    return tuple(versions) if versions else None


class State:
    def __init__(self, patcher, spec):
        layers, staged, self.fixed = spec
        self.uuid = patcher.patches_uuid
        self.name = type(patcher.model).__name__
        self.staged = staged
        self.large = staged > mm.total_vram*MIB*0.65
        paths={layer:prefix for prefix,layer in patcher.model.named_modules()}
        dense_sizes={}
        for layer,_ in layers:
            weight=layer.weight
            key=(paths[layer]+'.' if paths[layer] else '')+'weight'
            if (key in patcher.patches and key not in patcher.weight_wrapper_patches
                    and isinstance(weight,QuantizedTensor) and weight._layout_cls=='TensorWiseINT8Layout'
                    and getattr(weight._params,'convrot',False) and weight.dtype in DTYPES
                    and dense_patch_version(patcher.patches[key]) is not None):
                dense_sizes[layer]=aligned(weight.numel()*weight.element_size())
        # Virtual addresses only. AIMDO still decides which physical pages to back.
        extra_virtual=sum(max(0,size-aligned(layer.weight._qdata.nbytes)) for layer,size in dense_sizes.items())
        self.vbar = ModelVBAR(aligned(staged)+extra_virtual+32*MIB, DEVICE.index if DEVICE.index is not None else torch.cuda.current_device()) if staged else None
        self.layers = weakref.WeakKeyDictionary()
        self.hits = self.misses = self.fallback = 0
        self.reported = False
        self.normalized = 0
        self.quantized = 0
        self.raw_fp8 = 0
        self.patch_count = 0
        self.patch_sets = {k:tuple(v) for k,v in patcher.patches.items()}
        self.last_report = (0, 0, 0)
        self.next_layer = weakref.WeakKeyDictionary()
        self.previous = None
        self.streamed = weakref.WeakSet()
        if self.vbar is not None:
            self.vbar.prioritize()
        for layer, names in layers:
            bnb=is_bnb(layer,ops)
            quant=bnb or isinstance(layer.weight,QuantizedTensor)
            if quant:
                source=bnb_components(layer.weight) if bnb else components(layer.weight)
                if 'bias' in names:source['bias']=layer.bias
                source={n:normalize(t) for n,t in source.items()}
                if layer in dense_sizes:
                    source['weight']=source.pop('weight')
                geometry,size=layout(source.items())
                self.quantized+=1
            else:
                source=None
                geometry, size = layout((name,getattr(layer,name)) for name in names)
                self.raw_fp8 += int(any(getattr(layer,name).dtype in FP8_DTYPES for name in names))
            prefix=paths[layer]
            patches={n:LowVramPatch(key,self.patch_sets[key]) for n in names if (key:=(prefix+'.' if prefix else '')+n) in self.patch_sets}
            online={n:patcher.weight_wrapper_patches[key] for n in names
                    if (key:=(prefix+'.' if prefix else '')+n) in patcher.weight_wrapper_patches}
            self.patch_count+=len(patches.keys()|online.keys())
            offline=None
            if quant and 'weight' in patches and getattr(layer,'quant_format',None) in ('w3a8_int8','asym_w4a8_int8','w5a8_int8','w6a8_int8'):
                offline=OfflineConvRot(patches.pop('weight'))
            # A single fault and signature per module, like the gathered
            # weight/bias layout in ComfyUI. Padding keeps tensor starts aligned.
            alloc_size=max(size,geometry['weight'][0]+dense_sizes[layer]) if layer in dense_sizes else size
            entries = {"alloc":self.vbar.alloc(alloc_size), "geometry":geometry, "source_size":size,
                       "signature":None, "versions":{}, "views":{}, "quant":quant, "source":source, "names":names, "patches":patches,
                       "path":prefix, "online":online, "offline":offline,
                       "original":layer.weight if quant else None, "original_bias":getattr(layer,"bias",None) if quant else None,
                       "bnb":bnb, "bnb_state":layer.weight.quant_state if bnb else None}
            self.layers[layer] = (layer.parameters_manual_cast, entries)
            if layer in dense_sizes:
                entries['dense_size']=dense_sizes[layer]
            elif dense_sizes and not quant and 'weight' in patches and dense_patch_version(patches['weight'].values) is not None:
                entries['compact_float']=True

    def spec(self):
        return ([(layer, entry["names"]) for layer, (_,entry) in self.layers.items()], self.staged, self.fixed)

    def loaded(self):
        return self.fixed + (self.vbar.loaded_size() if self.vbar is not None else 0)


def close_transfer():
    global TRANSFER
    if TRANSFER is not None:
        host_bytes=sum(slot.capacity for slot in TRANSFER.slots)
        cache_bytes=PIN_CACHE.bytes if PIN_CACHE is not None else 0
        print(f'[Forge Dynamic VRAM] Before ring close: PID={os.getpid()}, prepared_host={cache_bytes/MIB:.1f} MiB, ring_host={host_bytes/MIB:.1f} MiB, known_host_bytes={(host_bytes+cache_bytes)/MIB:.1f} MiB')
        TRANSFER.close()
        print('[Forge Dynamic VRAM] '+TRANSFER.stats())
        TRANSFER=None


def release(root):
    state = STATES.get(root)
    if state is None:
        return
    for handle in getattr(state,'group_handles',()):
        handle.remove()
    for group in getattr(state,'groups',()):
        group.detach()
    PENDING.drain()
    close_transfer()
    if PIN_CACHE is not None:
        PIN_CACHE.release(root,DEVICE)
    torch.cuda.synchronize(DEVICE)
    from comfy_aimdo.host_buffer import cleanup_file_reader
    cleanup_file_reader()
    for layer, (old, entries) in list(state.layers.items()):
        LAYERS.pop(layer,None)
        if 'force_cast_before' in entries:
            if entries['force_cast_before'] is None:
                layer.__dict__.pop('forge_force_cast_weights',None)
            else:
                layer.forge_force_cast_weights=entries['force_cast_before']
        restore = entries.get("restore_embedding")
        if restore is not None:restore()
        restore = entries.get("restore_bnb")
        if restore is not None:restore()
        layer.parameters_manual_cast = old
        entries.clear()
    state.layers.clear()
    print(f'[Forge Dynamic VRAM] Released {state.name} VBAR: hits={state.hits}, loads={state.misses}, fallback={state.fallback}; event waits={PENDING.waits}, events={PENDING.events}, queue peak={PENDING.peak}')
    if state.vbar is not None:
        state.vbar.free_memory(1<<60)
    ACTIVE_ROOTS.discard(root)
    STATES.pop(root,None)
    del state
    root.model_loaded_weight_memory = 0
    root.model_offload_buffer_memory = 0
    root.model_lowvram = False
    root.current_weight_patches_uuid = None


def prepare(patcher, spec):
    root = patcher.model
    old = STATES.get(root)
    if old is not None and old.uuid == patcher.patches_uuid:
        if old.vbar is not None:
            old.vbar.prioritize()
        if PIN_CACHE is not None:
            PIN_CACHE.bind(root,DEVICE,(),old.staged).active=True
        patcher.current_device = DEVICE
        return
    if old is not None:
        release(root)
    # Canonical weights stay on CPU, and small non-pageable parameters/buffers on GPU.
    # Avoid _apply on packed parameters: Forge recreates QuantizedTensor
    # wrappers even on CPU -> CPU. Move only fixed tensors when needed.
    move_fixed_to_cpu(root)
    torch.cuda.empty_cache()
    extra, aliases = prepare_clip_embeddings(root)
    state = State(patcher,(spec[0],spec[1]+extra,spec[2]))
    STATES[root] = state
    try:
        with torch.no_grad():
            for layer in root.modules():
                if layer in state.layers:
                    entry=state.layers[layer][1]
                    if not entry['quant']:
                        for name in entry['geometry']:
                            p = getattr(layer,name)
                            canonical = canonical_parameter(p)
                            if canonical is not p:
                                layer._parameters[name] = canonical
                                state.normalized += 1
                    else:
                        # Quant kernels inspect input_scale independently; it is small and fixed.
                        if layer._parameters.get('input_scale') is not None:
                            layer._parameters['input_scale']=torch.nn.Parameter(layer.input_scale.to(DEVICE),requires_grad=False)
                    if entry['quant'] and (entry['patches'] or entry['online']):
                        entry['force_cast_before']=layer.__dict__.get('forge_force_cast_weights')
                        layer.forge_force_cast_weights=True
                    layer.parameters_manual_cast = True
                    LAYERS[layer] = state
                    if entry.get('bnb'):
                        entry['restore_bnb']=install_bnb_forward(layer,ops)
                    if isinstance(layer,torch.nn.Embedding):
                        dense_forward=None
                        if entry['quant'] and (entry['patches'] or entry['online']):
                            # The mixed operator exposes the keyword "input", the dense one "x".
                            def dense_forward(input,embedding=layer):
                                return ops.ForgeOperations.Embedding.forward(embedding,input)
                        entry["restore_embedding"] = install_embedding_bridge(layer,DEVICE,dense_forward)
                else:
                    # Do not call layer.to() recursively: that would also move staged children.
                    for name, p in list(layer.named_parameters(recurse=False)):
                        if layer in aliases and name == 'weight':
                            continue
                        if p.device != DEVICE:
                            layer._parameters[name] = torch.nn.Parameter(p.to(DEVICE), requires_grad=p.requires_grad)
                for name, b in list(layer.named_buffers(recurse=False)):
                    layer._buffers[name] = b.to(DEVICE)
        patcher.current_device = DEVICE
        root.model_loaded_weight_memory = state.fixed
        root.model_offload_buffer_memory = 0
        root.model_lowvram = True
        root.current_weight_patches_uuid = patcher.patches_uuid
        file_bytes=0
        state.file_owners=set()
        for layer in state.layers:
            for p in group_sources(state.layers[layer][1],layer).values():
                info=provenance(p)
                if info is not None:
                    file_bytes+=info.size
                    state.file_owners.add(info.owner)
        def group_ring():
            global TRANSFER
            if TRANSFER is None:
                TRANSFER=TransferRing(DEVICE,PIN_CACHE)
            return TRANSFER
        with torch.inference_mode():
            prepare_offline_convrot(state)
        state.groups,state.group_handles=install_groups(root,state,DEVICE,PENDING,group_ring)
        install_block_queues(root,state,DEVICE,PENDING,group_ring,group_sources,state.groups,state.group_handles)
        if PIN_CACHE is not None:
            keys=[id(layer) for layer in state.layers]
            keys.extend(patch.cache_key for _,entry in state.layers.values() for patch in entry['patches'].values())
            PIN_CACHE.bind(root,DEVICE,keys,state.staged).active=True
        print(f'[Forge Dynamic VRAM] {state.name} file-backed staged weights: {file_bytes/MIB:.1f}/{state.staged/MIB:.1f} MiB')
        print(f'[Forge Dynamic VRAM] AIMDO {state.name} staged: {state.staged/MIB:.1f} MiB; fixed: {state.fixed/MIB:.1f} MiB; layers: {len(state.layers)}; zero-copy normalized inference weights: {state.normalized}; packed layers: {state.quantized}; raw FP8 layers: {state.raw_fp8}; LoRA parameters: {state.patch_count}')
    except BaseException:
        release(root)
        move_fixed_to_cpu(root)
        patcher.current_device = patcher.offload_device
        raise


def group_sources(entry,layer):
    if entry.get("quant"):
        if layer.weight is not entry['original'] or getattr(layer,'bias',None) is not entry['original_bias']:
            raise RuntimeError('AIMDO packed weight was replaced outside its patcher; reload model')
        if entry.get('bnb') and layer.weight.quant_state is not entry['bnb_state']:
            raise RuntimeError('AIMDO NF4 quantization metadata was replaced; reload model')
        return entry["source"]
    sources = {}
    for name, (_, size, stored_dtype, shape) in entry["geometry"].items():
        p = getattr(layer,name,None)
        if (p is None or p.device.type != "cpu" or p.dtype != stored_dtype
                or tuple(p.shape) != shape or not p.is_contiguous()
                or p.numel()*p.element_size()!=size or p.is_inference()):
            actual = None if p is None else (p.device,p.dtype,tuple(p.shape),p.is_contiguous(),p.is_inference())
            raise RuntimeError(f"Staged weight changed unexpectedly: {entry.get('path',type(layer).__name__)}.{name}; expected contiguous versioned CPU {stored_dtype} {shape}, actual={actual}")
        sources[name] = p
    return sources


def fetch_components(state,layer,pinned,transfer=None):
    # Adapter for ComfyUI cast_modules_with_vbar / interpret_gathered_like:
    # fault first, resolve all physical tensors as one gathered allocation,
    # and keep the packed layout independent of the transfer mechanism.
    entry=state.layers[layer][1];alloc=entry['alloc']
    combined=entry.get('projection_group')
    if combined is not None:
        combined.cancel()
        combined.weight=None
    sources=group_sources(entry,layer);key=id(layer)
    slot=None
    if transfer is not None:
        slot=transfer.find(key,sources)
    ticket=entry.pop('block_ticket',None)
    if ticket is not None:
        sig,ready=ticket
        if ready is not None:
            torch.cuda.current_stream(DEVICE).wait_event(ready)
        entry['block_unit'].consumed+=1
    else:
        sig=vbar_fault(alloc)
    if sig is None:
        state.fallback+=1
        if transfer is not None:
            if slot is not None:transfer.prefetch_hits+=1
            else:
                # Preserve a valid future ticket across intervening resident hits.
                if 'block_unit' in entry:
                    slot=transfer.stage(key,entry['geometry'],entry.get('source_size',alloc[2]),sources)
                if slot is None:
                    transfer.discard(key)
                    slot=transfer.stage(key,entry['geometry'],entry.get('source_size',alloc[2]),sources)
            if slot is not None:
                pinned.append(slot)
                return slot.consume_parts(entry['geometry'])
            transfer.direct+=1
        return {n:p.to(DEVICE,non_blocking=p.is_pinned()) for n,p in sources.items()}
    pinned.append(alloc)
    resident=sig is entry['signature'] or vbar_signature_compare(sig,entry['signature'])
    views=entry['views']
    if not views:
        raw=aimtorch.aimdo_to_tensor(alloc,DEVICE)
        for n,(offset,size,dt,shape) in entry['geometry'].items():
            views[n]=raw.narrow(0,offset,size).view(dt).view(shape)
    stale=[]
    for n,p in sources.items():
        previous=entry['versions'].get(n)
        if not resident or previous is None or previous[0]() is not p or previous[1]!=p._version:
            stale.append(n)
    if slot is not None and not stale:
        transfer.cancel(slot);slot=None
    if not stale:
        state.hits+=1
        return views
    entry['signature']=None
    if entry.pop('dense_version',None) is not None:
        stale=list(sources)
    if entry.pop('merged_float',None):
        stale=list(sources)
    offline=entry.get('offline')
    if offline is not None:
        offline.valid=False
        stale=list(sources)
    try:
        prefetched=slot.consume_parts(entry['geometry']) if slot is not None else {}
        if slot is not None:transfer.promoted+=1
        if stale and slot is None and transfer is not None and hasattr(transfer,'copy_resident'):
            transfer.copy_resident(key,entry['geometry'],sources,views,stale,
                                   {n for n in stale if n not in entry['versions']})
        else:
            for n in stale:
                p=sources[n]
                if n in prefetched:views[n].copy_(prefetched[n],non_blocking=True)
                else:views[n].copy_(p,non_blocking=p.is_pinned())
        for n in stale:
            p=sources[n]
            entry['versions'][n]=(weakref.ref(p),p._version)
    finally:
        if slot is not None:slot.finish()
    entry['signature']=sig
    state.misses+=1
    return views


def resident_weights(entry,layer,dtypes):
    """Validate the eager views at point of use while the block range is held."""
    logical=getattr(layer,'_forge_aimdo_logical_dtype',{})
    for name,(_,_,dtype,shape) in entry['geometry'].items():
        p=getattr(layer,name,None)
        previous=entry['versions'].get(name)
        requested=dtypes[1] if name=='bias' else dtypes[0]
        # Contiguous shape and scalar dtype also determine the exact byte size.
        if (p is None or previous is None or previous[0]() is not p or p.is_inference() or p._version!=previous[1]
                or p.device.type!='cpu' or p.dtype!=dtype or p.shape!=shape or not p.is_contiguous()
                or logical.get(name,dtype)!=dtype or (requested is not None and requested!=dtype)):
            return None
    views=entry['views']
    return views['weight'],views.get('bias')


def fetch_group(state,layer,dtype,pinned,transfer=None):
    dtypes=dtype if isinstance(dtype,tuple) else (dtype,dtype)
    entry=state.layers[layer][1]
    compact=entry.get('compact_float',False)
    if compact:
        version=dense_patch_version(entry['patches']['weight'].values)
        logical_dtype=getattr(layer,'_forge_aimdo_logical_dtype',{}).get('weight',layer.weight.dtype)
        if entry.get('float_version')!=(version,logical_dtype) and 'weight' in entry.get('merged_float',()):
            entry['signature']=None
    views=fetch_components(state,layer,pinned,transfer)
    if entry.get('patches') and views is entry['views']:
        logical=getattr(layer,'_forge_aimdo_logical_dtype',{})
        merged=entry.setdefault('merged_float',set())
        for name,patch in entry['patches'].items():
            value=views[name]
            dt=logical.get(name,value.dtype)
            compact_weight=compact and name=='weight' and version is not None
            if compact and name=='weight' and not compact_weight:
                continue
            if name in merged or (dt!=value.dtype and not (compact_weight and dt.itemsize==value.element_size())):
                continue
            try:
                prepared=patch.prepare(PIN_CACHE,DEVICE)
                base=value.to(dt)
                result=compact_linear_lora(base,prepared,None) if compact_weight else None
                if result is None:result=apply_lora(base,prepared,dt,None)
                value.view(dt).copy_(result)
                merged.add(name)
                if compact_weight:
                    entry['float_version']=(version,dt)
                    entry['dense_inputs']=tuple(p[1].weights[:2] for p in patch.values)
            except BaseException:
                entry['signature']=None
                merged.clear()
                raise
        if compact and 'weight' in merged and 'weight' in logical:
            views=dict(views,weight=views['weight'].view(logical['weight']))
    return tuple((views[n] if dt is None or views[n].dtype==dt else views[n].to(dt)) if n in views else None
                 for n,dt in zip(('weight','bias'),dtypes))


def fetch_packed(state,layer,dtype,pinned,transfer=None):
    entry=state.layers[layer][1]
    if 'dense_size' in entry:
        version=dense_patch_version(entry['patches']['weight'].values)
        if entry.get('dense_version') is not None and entry['dense_version']!=version:
            entry['signature']=None
    parts=fetch_components(state,layer,pinned,transfer)
    if parts is entry['views'] and entry.get('dense_version') is not None:
        weight=entry['dense_view']
    else:
        weight=rebuild(layer.weight,parts,QuantizedTensor)
    offline=entry.get('offline')
    resident=parts is entry['views']
    if offline is not None and (not resident or not offline.valid):
        try:
            weight=offline.apply(layer,weight,weight if resident else None)
        except BaseException:
            entry['signature']=None
            offline.valid=False
            raise
    if dtype[0] is not None and weight.dtype!=dtype[0]:weight=weight.to(dtype=dtype[0])
    bias=parts.get('bias')
    if bias is not None and dtype[1] is not None and bias.dtype!=dtype[1]:bias=bias.to(dtype[1])
    return weight,bias


def compact_linear_lora(packed,prepared,requested):
    """Single ordinary offline Linear LoRA, with Forge's rounding order."""
    from modules_forge.packages.comfy.weight_adapter.lora import LoRAAdapter
    _,values=prepared
    quant=isinstance(packed,QuantizedTensor)
    if (quant and (packed._layout_cls!='TensorWiseINT8Layout' or not getattr(packed._params,'convrot',False))
            or packed.dtype not in (torch.float16,torch.bfloat16,torch.float32) or len(values)!=1):
        return None
    strength,adapter,model_strength,offset,function=values[0]
    if type(adapter) is not LoRAAdapter or model_strength!=1 or offset is not None or function is not None:
        return None
    up,down,alpha,mid,dora,reshape=adapter.weights
    if (mid is not None or dora is not None or reshape is not None or up.ndim!=2 or down.ndim!=2
            or (up.shape[0],down.shape[1])!=tuple(packed.shape) or up.shape[1]!=down.shape[0]):
        return None
    # Forge computes the product in float32 even when the accumulator is fp16.
    # Scale the private product in place, then round it before adding the base.
    compute=mm.lora_compute_dtype(packed.device)
    delta=torch.mm(mm.cast_to_device(up,packed.device,torch.float32),
                   mm.cast_to_device(down,packed.device,torch.float32))
    delta.mul_(strength*(alpha/down.shape[0] if alpha is not None else 1.0))
    delta=delta.to(compute)
    base=packed.dequantize() if quant else packed
    stored=base.dtype
    result=base.to(dtype=compute,copy=not quant and base.dtype==compute).add_(delta).to(stored)
    return result if requested is None else result.to(requested)


def apply_lora(value,patch,stored_dtype,requested):
    if patch is None:return value
    from backend.patcher.lora import merge_lora_to_weight,string_to_seed
    from backend.float import stochastic_rounding
    key,values=patch
    # Merge into a private GPU tensor, NEVER mutate the mmap or cached VBAR view.
    temp=value.to(dtype=mm.lora_compute_dtype(value.device),copy=True)
    out=merge_lora_to_weight(list(values),temp,key)
    if out.shape!=value.shape:raise RuntimeError('AIMDO: shape-changing LoRA unsupported')
    out=stochastic_rounding(out,stored_dtype,seed=string_to_seed(key))
    return out.to(requested) if requested is not None else out


class Lease:
    def __init__(self, alloc, refs, state=None, layer=None, ring=None):
        self.alloc = alloc
        self.refs = refs
        self.state,self.layer,self.ring=state,layer,ring

    def finish(self,success=True):
        if self.alloc is not None:
            if isinstance(self.alloc,tuple):PENDING.append(self.alloc,self.refs)
            else:self.alloc.finish()
            self.alloc=None
        if success and self.ring is not None:
            ref=self.state.next_layer.get(self.layer)
            nxt=ref() if ref is not None else None
            if nxt is not None and nxt in self.state.streamed and nxt in self.state.layers:
                entry=self.state.layers[nxt][1]
                if 'block_unit' in entry:
                    return
                self.ring.stage(id(nxt),entry['geometry'],entry.get('source_size',entry['alloc'][2]),group_sources(entry,nxt),speculative=True)


def require_plan(patcher, force=False):
    if force:
        raise RuntimeError('[Forge Dynamic VRAM] Forced full load/weight patches are unsupported in exclusive mode. Disable AIMDO and restart.')
    spec, reason = plan(patcher)
    if spec is None:
        raise RuntimeError('[Forge Dynamic VRAM] Unsupported '+type(patcher.model).__name__+': '+reason+'. Disable AIMDO and restart; native fallback is prohibited.')
    return spec


def report(state):
    counts = (state.hits,state.misses,state.fallback)
    if counts != state.last_report:
        h,m,f = (a-b for a,b in zip(counts,state.last_report))
        if PIN_CACHE is not None:
            print('[Forge Dynamic VRAM] '+PIN_CACHE.stats()+f'; direct file reads={FILE_READS}')
        print(f'[Forge Dynamic VRAM] {state.name} VBAR stats: hits={h}, loads={m}, fallback={f}; resident={state.loaded()/MIB:.1f} MiB')
        groups=getattr(state,'groups',())
        offline=[entry['offline'] for _,entry in state.layers.values() if entry.get('offline')]
        if offline:
            print(f"[Forge Dynamic VRAM] {state.name} offline ConvRot: targets={len(offline)}, cumulative requantizations={sum(p.merges for p in offline)}")
        dense=[entry for _,entry in state.layers.values() if 'dense_size' in entry]
        if dense:
            print(f"[Forge Dynamic VRAM] {state.name} INT8 offline LoRA: targets={len(dense)}, cumulative fills={sum(e.get('dense_fills',0) for e in dense)}, reuse={sum(e.get('dense_hits',0) for e in dense)}")
        if groups:
            print(f"[Forge Dynamic VRAM] {state.name} group totals: prefetch fills={sum(getattr(g,'fills',0) for g in groups)}, consumed={sum(getattr(g,'consumed',0) for g in groups)}, resident block hits={sum(getattr(g,'range_hits',0) for g in groups)}, combined={sum(getattr(g,'combinations',0) for g in groups)}, combined reuse={sum(getattr(g,'reuses',0) for g in groups)}")
        state.last_report = counts


def retire(patcher):
    release(patcher.model)
    moved=move_fixed_to_cpu(patcher.model)
    print(f'[Forge Dynamic VRAM] Retired {type(patcher.model).__name__}: {moved} fixed device tensors offloaded; CPU weights untouched')
    patcher.current_device = patcher.offload_device


def clip_token_bridge(original):
    """Forge SDClipModel uses embedding.weight.device as its compute device.

    Staged embedding weights intentionally live on CPU, but token indices,
    attention masks and extra embeddings must be created on the CUDA device.
    Only redirect CLIP instances whose actual embedding is managed by AIMDO.
    """
    def process_tokens(self, tokens, device):
        embedding = self.transformer.get_input_embeddings()
        if embedding in LAYERS:
            device = DEVICE
        return original(self, tokens, device)
    return process_tokens


def assign_packed_storage(model):
    if not PACKED_READY:return
    count=stored=physical=0
    for layer in model.modules():
        w=getattr(layer,'weight',None)
        if not isinstance(w,QuantizedTensor) or not eligible_layer(layer,MANAGED_CLASSES):continue
        try:parts=components(w)
        except (ValueError,TypeError,AttributeError):continue
        physical+=sum(t.numel()*t.element_size() for t in parts.values())
        mapped={n:native_view(t,packed=True) for n,t in parts.items()}
        if not any(t is not None for t in mapped.values()):continue
        for n,t in mapped.items():
            if t is not None:
                parts[n]=t;count+=1;stored+=t.numel()*t.element_size()
        with torch.inference_mode(False),torch.no_grad():
            layer._parameters['weight']=torch.nn.Parameter(rebuild(w,parts,QuantizedTensor),requires_grad=False)
    if physical:print(f'[Forge Dynamic VRAM] Packed physical ModelMMAP: {count} components, {stored/MIB:.1f}/{physical/MIB:.1f} MiB')


def install_file_backing():
    global PIN_CACHE
    PIN_CACHE = DynamicPins()
    # Patch both the public helper and any aliases already imported by the
    # Forge loader. Future imports see the wrapped function automatically.
    from backend import utils as forge_utils
    import sys
    original=forge_utils.load_torch_file
    wrapped=file_loader(original)
    for module_name in ('backend.utils','backend.loader'):
        module=sys.modules.get(module_name)
        if module is not None and getattr(module,'load_torch_file',None) is original:
            module.load_torch_file=wrapped
    from backend import state_dict as forge_state_dict
    original_assign=forge_state_dict.load_state_dict
    assign=assignment_bridge(original_assign,MANAGED_CLASSES,assign_packed_storage)
    for module_name in ('backend.state_dict','backend.loader'):
        module=sys.modules.get(module_name)
        if module is not None and getattr(module,'load_state_dict',None) is original_assign:
            module.load_state_dict=assign
    from backend.patcher.vae import VAE
    VAE.__init__=vae_dtype_bridge(VAE.__init__,MANAGED_CLASSES)
    print('[Forge Dynamic VRAM] ModelMMAP file-slice loader + deferred assignment installed; VAE dtype bridge active')


def install_sampler():
    from _forge_aimdo_sampling import SamplingMemory, pending_bound
    from comfy_aimdo.model_vbar import vbars_analyze
    from importlib import import_module
    sampler=import_module('backend.sampling.sampling_function')
    if sampler.memory_management is mm:
        sampler.memory_management=SamplingMemory(mm,vbars_analyze,lambda:pending_bound(PENDING))
        print('[Forge Dynamic VRAM] Sampler: physical free + reclaimable VBAR (native reserve remains disabled)')


def prioritize_prompt_denoiser(manager,states):
    if manager is None or not manager.denoisers or manager.denoisers[-1] is None:
        return
    denoiser=manager.denoisers[-1]()
    state=states.get(denoiser.model) if denoiser is not None else None
    if state is not None and state.uuid==denoiser.patches_uuid and state.vbar is not None and state.vbar.loaded_size():
        state.vbar.prioritize()


def install(device, clip_class=None):
    global DEVICE, INSTALLED, MANAGED_CLASSES
    if INSTALLED:
        return
    DEVICE = device
    names = ('Linear','Conv1d','Conv2d','Conv3d','GroupNorm','LayerNorm','RMSNorm','Embedding')
    MANAGED_CLASSES = tuple(getattr(ops.ForgeOperations,n) for n in names if hasattr(ops.ForgeOperations,n))
    if hasattr(ops,'TiledOperations'):
        MANAGED_CLASSES += (ops.TiledOperations.Conv2d,)
    old_cast = ops.weights_manual_cast
    old_worker = ops.main_stream_worker
    block_lease=object()
    old_loaded_size = ModelPatcher.loaded_size
    if clip_class is not None:
        clip_class.process_tokens = clip_token_bridge(clip_class.process_tokens)
        print('[Forge Dynamic VRAM] CLIP token device bridge installed; managed Embedding index bridge enabled')

    def conditioning_role(name):
        name=name.lower()
        if 'textencoder' in name or name.startswith('clip'):return 'encoder'
        if 'vae' in name or 'autoencoder' in name:return 'vae'
        return None

    def cast(layer,x=None,*,dtype=None,device=None,bias_dtype=None,weight_fn=None,bias_fn=None,skip_weight_dtype=False,skip_bias_dtype=False):
        global TRANSFER
        state = LAYERS.get(layer)
        if state is None:
            # This is ordinary compute casting for non-paged fixed weights,
            # not the native Forge model-loading policy.
            return old_cast(layer,x,dtype=dtype,device=device,bias_dtype=bias_dtype,weight_fn=weight_fn,bias_fn=bias_fn,skip_weight_dtype=skip_weight_dtype,skip_bias_dtype=skip_bias_dtype)
        target = x.device if x is not None else device
        target_dtype = x.dtype if x is not None else dtype
        if target != DEVICE or weight_fn is not None or bias_fn is not None or layer.weight_function or layer.bias_function:
            raise RuntimeError(f'[Forge Dynamic VRAM] Unsupported active layer operation: {state.name}/{type(layer).__name__}; input={target}, expected={DEVICE}, weight_fn={weight_fn is not None}, bias_fn={bias_fn is not None}, wrappers={bool(layer.weight_function or layer.bias_function)}. Disable AIMDO and restart.')
        dtypes = (None if skip_weight_dtype else dtype or target_dtype, None if skip_bias_dtype else bias_dtype or target_dtype)
        entry = state.layers[layer][1]
        stream=torch.cuda.current_stream(DEVICE.index)
        unit=entry.get('block_unit')
        if unit is not None and unit.owner_stream is not None and not entry.get('online') and not entry.get('bnb'):
            if unit.owner_stream!=stream:
                # Return the span to its originating stream before switching ownership.
                unit.cancel()
            elif entry['signature'] is not None:
                weights=resident_weights(entry,layer,dtypes)
                if weights is not None:
                    unit.consumed+=1
                    state.hits+=1
                    return (*weights,block_lease)
        PENDING.prepare(stream,entry['alloc'])
        pinned=[]
        if state.large:
            if TRANSFER is None:TRANSFER=TransferRing(DEVICE,PIN_CACHE)
            if state.previous is not None and state.previous() is not None:
                state.next_layer[state.previous()]=weakref.ref(layer)
            state.previous=weakref.ref(layer)
        ring=TRANSFER if state.large else None
        if ring is not None:ring.cache_priority=0 if conditioning_role(state.name) else 1

        before=state.fallback
        before_misses=state.misses
        try:
            logical=getattr(layer,'_forge_aimdo_logical_dtype',{})
            raw_dtypes=tuple(None if name in logical else dt for name,dt in zip(('weight','bias'),dtypes))
            if entry.get('bnb'):
                parts=fetch_components(state,layer,pinned,ring)
                w=(parts['weight'],rebuild_state(entry['bnb_state'],parts))
                b=parts.get('bias')
                if b is not None and dtypes[1] is not None and b.dtype!=dtypes[1]:b=b.to(dtypes[1])
            elif entry.get('quant'):
                packed_dtype=(None,dtypes[1]) if "weight" in entry["patches"] or 'weight' in entry['online'] else dtypes
                w,b=fetch_packed(state,layer,packed_dtype,pinned,ring)
                for name,patch in entry.get('patches',{}).items():
                    cache_dense=(name=='weight' and 'dense_size' in entry and pinned and isinstance(pinned[0],tuple))
                    if cache_dense and entry.get('dense_version') is not None:
                        entry['dense_hits']=entry.get('dense_hits',0)+1
                        if dtypes[0] is not None:w=w.to(dtypes[0])
                        continue
                    prepared=patch.prepare(PIN_CACHE,DEVICE)
                    if name=='weight':
                        requested=None if cache_dense else dtypes[0]
                        compact=compact_linear_lora(w,prepared,requested)
                        if compact is None:
                            dense=w.dequantize()
                            w=apply_lora(dense,prepared,dense.dtype,requested)
                        else:
                            w=compact
                        if cache_dense:
                            version=dense_patch_version(patch.values)
                            if version is not None:
                                raw=aimtorch.aimdo_to_tensor(entry['alloc'],DEVICE)
                                view=raw.narrow(0,entry['geometry']['weight'][0],w.numel()*w.element_size()).view(w.dtype).view(w.shape)
                                sig=entry['signature']
                                entry['signature']=None
                                view.copy_(w)
                                entry.update(dense_view=view,dense_version=version,signature=sig,
                                             dense_inputs=tuple(p[1].weights[:2] for p in patch.values),
                                             dense_fills=entry.get('dense_fills',0)+1)
                                w=view
                            if dtypes[0] is not None:w=w.to(dtypes[0])
                    else:
                        b=apply_lora(b,prepared,b.dtype,dtypes[1])
            else:
                patches=entry.get('patches',{})
                raw_dtypes=tuple(None if name in patches else dt for name,dt in zip(('weight','bias'),raw_dtypes))
                w,b = fetch_group(state,layer,raw_dtypes,pinned,ring)
                w=compute_dtype(w,logical.get('weight'),None if 'weight' in patches else dtypes[0])
                b=compute_dtype(b,logical.get('bias'),None if 'bias' in patches else dtypes[1])
                merged=entry.get('merged_float',()) if pinned and isinstance(pinned[0],tuple) else ()
                if 'weight' in merged:
                    if dtypes[0] is not None:w=w.to(dtypes[0])
                elif 'weight' in patches:
                    prepared=patches['weight'].prepare(PIN_CACHE,DEVICE)
                    result=compact_linear_lora(w,prepared,dtypes[0]) if entry.get('compact_float') else None
                    w=apply_lora(w,prepared,w.dtype,dtypes[0]) if result is None else result
                if 'bias' in merged:
                    if dtypes[1] is not None:b=b.to(dtypes[1])
                elif 'bias' in patches:
                    b=apply_lora(b,patches['bias'].prepare(PIN_CACHE,DEVICE),b.dtype,dtypes[1])
            # Forge OnlineLoRAPatch reads live schedule coefficients each call.
            # Wrappers may modify their argument in place; keep the VBAR view immutable.
            for name,wrappers in entry['online'].items():
                value=w if name=='weight' else b
                requested=dtypes[0 if name=='weight' else 1]
                value=value.dequantize() if isinstance(value,QuantizedTensor) else value.clone()
                if requested is not None:
                    value=value.to(requested)
                for wrapper in wrappers:
                    value=wrapper(value)
                if name=='weight':w=value
                else:b=value
        except BaseException:
            if pinned:
                if isinstance(pinned[0],tuple):PENDING.append(pinned[0],(layer.weight,layer.bias))
                else:pinned[0].finish()
            raise
        if state.fallback!=before or state.misses!=before_misses:
            for p in group_sources(entry,layer).values():mark_dirty(p)
        if ring is not None:
            if state.fallback!=before:state.streamed.add(layer)
            else:state.streamed.discard(layer)
        if not state.reported:
            print(f'[Forge Dynamic VRAM] First real {state.name} {type(layer).__name__} executed through VBAR')
            state.reported=True
        return w,b,Lease(pinned[0] if pinned else None,(w,b,layer.weight,layer.bias),state,layer,ring)

    @contextlib.contextmanager
    def worker(weight,bias,signal):
        if signal is block_lease:
            yield
        elif isinstance(signal,Lease):
            success=False
            try:
                yield
                success=True
            finally:
                signal.finish(success)
        else:
            with old_worker(weight,bias,signal):
                yield

    def loaded_size(self):
        state=STATES.get(self.model)
        return state.loaded() if state else old_loaded_size(self)

    def load(self,device_to=None,lowvram_model_memory=0,force_patch_weights=False,full_load=False):
        prepare(self,require_plan(self,force_patch_weights or full_load))

    def patch_model(self,device_to=None,lowvram_model_memory=0,load_weights=True,force_patch_weights=False):
        spec=require_plan(self,force_patch_weights)
        if load_weights:
            prepare(self,spec)
        return self.model

    def partial_load(self,device_to,extra_memory=0,force_patch_weights=False):
        before=self.loaded_size()
        prepare(self,require_plan(self,force_patch_weights))
        return max(0,self.loaded_size()-before)

    def unpatch(self,device_to=None,unpatch_weights=True):
        if not unpatch_weights:
            return
        if self.model in STATES:
            retire(self)
        elif self.backup or self.object_patches_backup:
            raise RuntimeError('[Forge Dynamic VRAM] Unexpected native backup; restart in native mode')

    def detach(self,unpatch_all=True):
        # Shared clones must not tear down each other's VBAR at destruction.
        if unpatch_all and self.model in STATES:
            retire(self)
        return self.model

    def partial_unload(self,device_to,memory_to_free=0,force_patch_weights=False):
        state=STATES.get(self.model)
        if state is None or state.vbar is None:
            return 0
        PENDING.drain()
        return state.vbar.free_memory(max(0,int(memory_to_free)))

    def cleanup_registry():
        mm.current_loaded_models[:] = [r for r in mm.current_loaded_models if r.model is not None and r.model.model in STATES]

    def register(patcher):
        # Keep Forge's public bookkeeping list for extensions, not its budget policy.
        cleanup_registry()
        for r in list(mm.current_loaded_models):
            if r.model.model is patcher.model:
                mm.current_loaded_models.remove(r)
        record = mm.LoadedModel(patcher)
        record.real_model = weakref.ref(patcher.model)
        record.model_finalizer = weakref.finalize(patcher.model,lambda:None)
        record.model_finalizer.atexit = False
        mm.current_loaded_models.insert(0,record)

    last_requested=set()

    def load_models(models,memory_required=0,force_patch_weights=False,minimum_memory_required=None,force_full_load=False):
        global TRANSFER
        nonlocal last_requested
        models=list(models)
        unique=[]
        seen=set()
        for patcher in models:
            for m in [patcher,*patcher.model_patches_models()]:
                if id(m.model) not in seen:
                    unique.append(m)
                    seen.add(id(m.model))
        if not unique:
            return
        # Preflight the entire request, not just diffusion. No fallback to old_load_models.
        specs=[require_plan(m,force_patch_weights or force_full_load) for m in unique]
        PENDING.drain()
        requested=set(seen)
        roles={conditioning_role(type(m.model).__name__) for m in unique}
        # Forge reference conditioning calls Encoder -> VAE -> Encoder.
        # Keep the complementary component in the active set during this
        # sequence. AIMDO can still reclaim pages under VRAM pressure.
        # A diffusion or unrelated request ends the conditioning group.
        if None not in roles and roles:
            for root in list(ACTIVE_ROOTS):
                role=conditioning_role(type(root).__name__)
                if role is not None and role not in roles and root in STATES:
                    seen.add(id(root))
        changed=requested!=last_requested or any(id(root) not in seen for root in ACTIVE_ROOTS)
        if changed:
            close_transfer()
        import psutil
        # Do not impose a separate 6 GiB working-set trim threshold.
        # ComfyUI bounces dirty mappings at node cleanup. Forge has different
        # phase boundaries; keep the existing selective, synchronized bounce,
        # but use the same headroom as the existing host-cache pressure policy.
        # This is a soft cleanup trigger, never an allocation veto.
        if PIN_CACHE is not None:
            available=psutil.virtual_memory().available
            if available < PIN_CACHE.headroom:
                incoming=set().union(*(getattr(s,'file_owners',set()) for root,s in STATES.items() if id(root) in seen))
                inactive=set().union(*(getattr(s,'file_owners',set()) for root,s in STATES.items() if id(root) not in seen))-incoming
                candidates=inactive.intersection(DIRTY)
                if candidates:
                    torch.cuda.synchronize(DEVICE)
                    n=bounce_dirty(candidates)
                    print(f'[Forge Dynamic VRAM] Inactive ModelMMAP working sets released: {n}; RAM available={psutil.virtual_memory().available/MIB:.0f} MiB; before={available/MIB:.0f} MiB; headroom={PIN_CACHE.headroom/MIB:.0f} MiB')
        if PIN_CACHE is not None:
            PIN_CACHE.activate(requested,DEVICE)
            if changed:
                PIN_CACHE.boundary_pressure()
        for root in list(ACTIVE_ROOTS):
            if id(root) not in requested:
                state=STATES.get(root)
                if state:
                    report(state)
                    # Retain the learned miss/next-layer pattern across VAE
                    # handoffs; every speculative ticket still checks versions
                    # and the actual VBAR signature before consumption.
                    state.previous=None
                    # Like ComfyUI's ModelPatcherDynamic.load, the incoming
                    # model is prioritized by prepare().  Do not additionally
                    # push the previous phase to the bottom of the VBAR queue:
                    # it may be reused immediately after a small VAE decode.
                    # AIMDO can still evict unpinned pages on demand.
        for root in list(ACTIVE_ROOTS):
            if id(root) not in seen:ACTIVE_ROOTS.discard(root)
        last_requested=requested
        # No GPU Weights, Forge reservation, minimum-memory budgets, or native swaps.
        for m,spec in zip(unique,specs):
            prepare(m,spec)
            ACTIVE_ROOTS.add(m.model)
            register(m)
        if roles=={'encoder'} and PIN_CACHE is not None:
            # Forge re-enters conditioning between sampler runs. The encoder
            # visits each weight once, while the same denoiser will use its
            # prepared pages on every step. Only change AIMDO eviction order.
            prioritize_prompt_denoiser(PIN_CACHE,STATES)
        if PIN_CACHE is not None:
            PIN_CACHE.activate(requested,DEVICE)
            # Preallocate only for models likely to stream. A small model or
            # a fully resident CLIP should not reserve 512 MiB unnecessarily.
            sizes=[entry['source_size'] for root in ACTIVE_ROOTS
                   if id(root) in requested and STATES[root].staged > mm.total_vram*MIB*.75
                   for _,entry in STATES[root].layers.values()
                   if entry['source_size']<=256*MIB]
            if sizes:
                if TRANSFER is None:TRANSFER=TransferRing(DEVICE,PIN_CACHE)
                if not TRANSFER.reserved:
                    count=TRANSFER.reserve(max(sizes))
                    print(f'[Forge Dynamic VRAM] Phase transfer workspace: {count}/2 slots; {TRANSFER.reserved/MIB:.1f} MiB')
        for record in mm.current_loaded_models:
            record.currently_used = record.model is not None and record.model.model in ACTIVE_ROOTS
        print('[Forge Dynamic VRAM] AIMDO active: '+', '.join(type(m.model).__name__ for m in unique))
        if seen!=requested:
            print('[Forge Dynamic VRAM] Conditioning companion retained: '+', '.join(type(root).__name__ for root in ACTIVE_ROOTS if id(root) not in requested))

    def free_memory(memory_required,device,keep_loaded=None):
        # Explicit callers may request room for activations/external modules.
        # Never pass this request to Forge's weight-budget manager.
        if torch.device(device).type != 'cuda':
            return []
        PENDING.drain()
        close_transfer()
        cleanup_registry()
        keep={id(r.model.model) for r in (keep_loaded or []) if r.model is not None}
        removed=[]
        if memory_required >= 1e25:
            for r in list(mm.current_loaded_models):
                if id(r.model.model) not in keep:
                    retire(r.model)
                    mm.current_loaded_models.remove(r)
                    removed.append(r)
            # Also retire orphan roots whose patcher was collected.
            for root in list(STATES):
                if id(root) not in keep:
                    release(root)
                    move_fixed_to_cpu(root)
            torch.cuda.empty_cache()
            return removed
        # Drop only VBAR pages for explicitly requested workspace, not model state.
        torch.cuda.empty_cache()
        need=max(0,int(memory_required-mm.get_free_memory(DEVICE)))
        for root,state in sorted(list(STATES.items()),key=lambda pair: pair[0] in ACTIVE_ROOTS):
            if need<=0:
                break
            if id(root) not in keep and state.vbar is not None:
                need-=state.vbar.free_memory(need)
        return removed

    def unload_model(model):
        found=model.model in STATES
        if found:
            retire(model)
            cleanup_registry()
        return found

    def model_load(record,lowvram_model_memory=0,force_patch_weights=False):
        load_models([record.model],force_patch_weights=force_patch_weights)
        return record.model.model

    def model_unload(record,memory_to_free=None,unpatch_weights=True):
        state=STATES.get(record.model.model)
        if state is None:
            return True
        if memory_to_free is not None and memory_to_free<state.loaded():
            if partial_unload(record.model,record.model.offload_device,memory_to_free)>=memory_to_free:
                return False
        retire(record.model)
        return True

    def reserved(*args,**kwargs):
        return 0

    def initial(*args,**kwargs):
        return torch.device('cpu')

    ops.weights_manual_cast=cast
    ops.main_stream_worker=worker
    # Preloaded mixed operators and ANIMA's fused RMS+RoPE call these aliases.
    import sys
    for module_name in ('backend.operations_mixed_precision','backend.nn.anima'):
        module=sys.modules.get(module_name)
        if module is not None and getattr(module,'weights_manual_cast',None) is old_cast:
            module.weights_manual_cast=cast
            module.main_stream_worker=worker
    if hasattr(ModelPatcher,'patch_weight_to_device'):
        def reject_weight_patch(self,*args,**kwargs):
            raise RuntimeError('[Forge Dynamic VRAM] Native weight mutation is disabled in AIMDO mode; direct native weight mutation is prohibited.')
        ModelPatcher.patch_weight_to_device=reject_weight_patch
    ModelPatcher.load=load
    ModelPatcher.patch_model=patch_model
    ModelPatcher.partially_load=partial_load
    ModelPatcher.unpatch_model=unpatch
    ModelPatcher.detach=detach
    ModelPatcher.partially_unload=partial_unload
    ModelPatcher.loaded_size=loaded_size
    mm.LoadedModel.model_memory_required=lambda self,device: 0
    mm.LoadedModel.model_load=model_load
    mm.LoadedModel.model_unload=model_unload
    mm.load_models_gpu=load_models
    mm.free_memory=free_memory
    mm.unload_model=unload_model
    mm.set_reserved_memory=reserved
    mm.extra_reserved_memory=reserved
    mm.minimum_inference_memory=reserved
    mm.unet_initial_load_device=initial
    mm.text_encoder_initial_device=initial
    mm.text_encoder_device=lambda:DEVICE
    mm.vae_device=lambda:DEVICE
    mm.unet_offload_device=initial
    mm.text_encoder_offload_device=initial
    mm.vae_offload_device=initial
    # Disable native async weight offload only; leave attention and CUDA allocator intact.
    mm.NUM_STREAMS=0
    ops.stream.should_use_stream=lambda:False
    mm.pin_memory=lambda tensor:False
    mm.unpin_memory=lambda tensor:None
    mm.use_more_memory=lambda *a,**k:None
    INSTALLED=True
    print('[Forge Dynamic VRAM] v0.0.29-test1 EXCLUSIVE (NF4 experiment): Forge weight budget / reserve / swap OFF; AIMDO manages supported model patchers')
