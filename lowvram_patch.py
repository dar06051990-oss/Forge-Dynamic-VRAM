from copy import copy
import weakref
import torch

from _forge_aimdo_weights import layout


class LowVramPatch:
    """Prepare Forge LoRAAdapter tensors using ComfyUI's gathered patch layout."""
    def __init__(self,key,values):
        self.key=key
        self.values=values
        self.cache_key=id(self)

    def prepare(self,manager,device):
        sources={}
        for i,patch in enumerate(self.values):
            adapter=patch[1]
            if not isinstance(getattr(adapter,'weights',None),tuple):
                continue
            for j,tensor in enumerate(adapter.weights):
                if isinstance(tensor,torch.Tensor) and tensor.device.type=='cpu' and tensor.numel():
                    sources[i,j]=tensor
        if not sources or manager is None:
            return self.key,self.values
        geometry,size=layout(sources.items())
        stream=torch.cuda.current_stream(device)
        def signature(items):
            return tuple((key,weakref.ref(t),None if t.is_inference() else t._version)
                         for key,t in items.items())
        def unchanged(saved,items):
            return len(saved)==len(items) and all(
                ref() is items.get(key) and version is not None and ref()._version==version
                for key,ref,version in saved)
        entry=manager.get(self.cache_key,geometry,size,sources,signature,unchanged,subset='patches')
        if entry is None:
            return self.key,self.values
        if entry['event'] is not None:
            stream.wait_event(entry['event'])
        try:
            raw=entry['raw'].to(device,non_blocking=entry['registered'])
            entry['event']=stream.record_event()
        except BaseException:
            stream.synchronize()
            raise
        prepared=list(self.values)
        for i,patch in enumerate(prepared):
            if not any(k==i for k,j in sources):
                continue
            adapter=copy(patch[1])
            parts=list(adapter.weights)
            for j in range(len(parts)):
                if (i,j) in geometry:
                    offset,n,dtype,shape=geometry[i,j]
                    parts[j]=raw.narrow(0,offset,n).view(dtype).view(shape)
            adapter.weights=tuple(parts)
            prepared[i]=(patch[0],adapter,*patch[2:])
        return self.key,prepared
