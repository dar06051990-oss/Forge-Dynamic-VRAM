"""Validated safetensors provenance and AIMDO native file transfers.
Keep Forge's copy-on-write tensors writable. ModelMMAP owns the native handle;
never expose its read-only view to Forge's weight conversion routines.
GPL-3.0-or-later.
"""
import json
import os
import struct
import math
from dataclasses import dataclass
import torch

MIB=1024**2
TYPES={'F16':torch.float16,'BF16':torch.bfloat16,'F32':torch.float32,
       'F64':torch.float64,'I8':torch.int8,'U8':torch.uint8,'I16':torch.int16,
       'I32':torch.int32,'I64':torch.int64,'BOOL':torch.bool}
for name,attr in [('F8_E4M3','float8_e4m3fn'),('F8_E4M3FN','float8_e4m3fn'),('F8_E5M2','float8_e5m2'),('F8_E8M0','float8_e8m0fnu'),('U16','uint16'),('U32','uint32'),('U64','uint64')]:
    if hasattr(torch,attr):TYPES[name]=getattr(torch,attr)
KEY='_forge_aimdo_file_slice'


def identity(path):
    s=os.stat(path)
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)


def parse_header(path):
    total=os.path.getsize(path)
    with open(path,'rb') as f:
        data=f.read(8)
        if len(data)!=8:raise ValueError('Incomplete safetensors header')
        n=struct.unpack('<Q',data)[0]
        if n>100_000_000 or n>total-8:raise ValueError('Invalid safetensors header size')
        header=json.loads(f.read(n))
    if not isinstance(header,dict):raise ValueError('Invalid safetensors header')
    out={}
    for key,info in header.items():
        if key=='__metadata__' or info.get('dtype') not in TYPES:continue
        start,end=info['data_offsets'];shape=tuple(info['shape']);dt=TYPES[info['dtype']]
        if not all(type(x) is int and x>=0 for x in shape) or not (0<=start<=end<=total-8-n):
            raise ValueError('Invalid tensor extent')
        if math.prod(shape)*dt.itemsize!=end-start:raise ValueError('Invalid tensor length')
        out[key]=(8+n+start,end-start,dt,shape)
    return out


@dataclass(frozen=True)
class Slice:
    owner:object
    offset:int
    size:int
    dtype:object
    shape:tuple
    version:int
    ptr:int


class Source:
    def __init__(self,path):
        from comfy_aimdo.model_mmap import ModelMMAP
        self.path=os.path.abspath(os.fspath(path))
        self.identity=identity(self.path)
        self.mapping=ModelMMAP(self.path)
        self.handle=self.mapping.get_file_handle()
        if not self.handle:raise RuntimeError('ModelMMAP file handle unavailable')

    def check(self):
        if identity(self.path)!=self.identity:
            raise RuntimeError('Model file changed while loaded; unload and reload it')


def attach(tensor,owner,extent):
    off,n,dt,shape=extent
    if (tensor.device.type!='cpu' or tensor.dtype!=dt or tuple(tensor.shape)!=shape
            or tensor.is_inference() or not tensor.is_contiguous() or tensor.storage_offset()!=0
            or tensor.untyped_storage().nbytes()!=n or n==0):return False
    setattr(tensor.untyped_storage(),KEY,Slice(owner,off,n,dt,shape,tensor._version,tensor.data_ptr()))
    return True


def provenance(t):
    if t.is_inference() or t.device.type!='cpu' or not t.is_contiguous():return None
    info=getattr(t.untyped_storage(),KEY,None)
    if (info is None or t._version!=info.version or t.data_ptr()!=info.ptr or t.storage_offset()!=0
            or t.dtype!=info.dtype or tuple(t.shape)!=info.shape or t.numel()*t.element_size()!=info.size):return None
    return info


def packed_provenance(t):
    # Forge uses view(dtype=...) for FP8 scale bytes. This is safe only when
    # the whole unchanged storage is represented, never after numerical cast.
    info=provenance(t)
    if info is not None:return info
    if t.is_inference() or t.device.type!='cpu' or not t.is_contiguous():return None
    info=getattr(t.untyped_storage(),KEY,None)
    if (info is None or t._version!=info.version or t.data_ptr()!=info.ptr or t.storage_offset()!=0
        or t.numel()*t.element_size()!=info.size or t.untyped_storage().nbytes()!=info.size
        or t.element_size()!=info.dtype.itemsize):return None
    # Only byte reinterpretations used for packed storage and scales.
    if t.element_size()!=1:return None
    return Slice(info.owner,info.offset,info.size,t.dtype,tuple(t.shape),t._version,t.data_ptr())


def loader(original):
    def load(ckpt,*args,**kwargs):
        # Obtain non-inference tensors at the origin so version counters are
        # shared by assign=True and unchanged aliases, not reset later.
        if not os.fspath(ckpt).lower().endswith(('.safetensors','.sft')):
            return original(ckpt,*args,**kwargs)
        device=kwargs.get('device')
        if device is not None and torch.device(device).type!='cpu':return original(ckpt,*args,**kwargs)
        owner=Source(ckpt)
        header=parse_header(ckpt)
        with torch.inference_mode(False),torch.no_grad():
            result=original(ckpt,*args,**kwargs)
        sd=result[0] if isinstance(result,tuple) else result
        count=total=0
        for key,t in sd.items():
            if key in header and attach(t,owner,header[key]):
                count+=1;total+=header[key][1]
        owner.check()
        print(f'[Forge Dynamic VRAM] ModelMMAP file provenance: {os.path.basename(os.fspath(ckpt))}; {count} tensors, {total/MIB:.1f} MiB')
        return result
    return load


def copy_file(t,dest,stream=None,host=None,host_offset=0,destination2=None):
    info=provenance(t)
    if info is None or dest.dtype!=t.dtype or tuple(dest.shape)!=tuple(t.shape) or not dest.is_contiguous():return False
    info.owner.check()
    if host is not None:
        if destination2 is None:
            host.read_file_slice(info.owner.handle,info.offset,info.size,offset=host_offset)
        else:
            if (stream is None or destination2.device.type!='cuda' or destination2.dtype!=t.dtype
                    or tuple(destination2.shape)!=tuple(t.shape) or not destination2.is_contiguous()):return False
            # ComfyUI read_tensor_file_slice_into: fill a pinned host region
            # and schedule its H2D transfer in the same native reader call.
            host.read_file_slice(info.owner.handle,info.offset,info.size,offset=host_offset,
                                 stream=stream.cuda_stream,device_ptr=destination2.data_ptr(),device=destination2.device.index)
    else:
        from comfy_aimdo.host_buffer import read_file_to_device
        if dest.device.type!='cuda':return False
        stream=stream or torch.cuda.current_stream(dest.device)
        read_file_to_device(info.owner.handle,info.offset,info.size,stream.cuda_stream,dest.data_ptr(),dest.device.index,mark_cold=False)
    return True
