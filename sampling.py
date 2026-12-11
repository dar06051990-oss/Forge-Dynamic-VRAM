"""Sampler-only dynamic memory estimate; do not alter global physical VRAM reporting."""

class SamplingMemory:
    def __init__(self,mm,analyze,pinned_bytes):
        object.__setattr__(self,'_mm',mm)
        object.__setattr__(self,'_analyze',analyze)
        object.__setattr__(self,'_pinned_bytes',pinned_bytes)

    def __getattr__(self,name):
        return getattr(self._mm,name)

    def __setattr__(self,name,value):
        setattr(self._mm,name,value)

    def get_free_memory(self,dev=None,torch_free_too=False):
        physical=self._mm.get_free_memory(dev,torch_free_too)
        if torch_free_too or getattr(dev,'type',None)!='cuda':return physical
        # Like ComfyUI ModelPatcher.get_free_memory, include reclaimable VBAR
        # pages in the estimate for batching. Unlike ComfyUI, we keep leases
        # pending through CUDA events, so subtract a conservative bound on
        # their pinned page count. The native AIMDO allocator decides eviction.
        reclaimable=max(0,self._analyze(dev.index)-self._pinned_bytes())
        return min(self._mm.get_total_memory(dev),physical+reclaimable)


def pending_bound(pending):
    page=32*1024**2
    allocations=list(pending.allocations)
    for _,a,_,_ in pending.queue.items:allocations.extend(a)
    return sum(((alloc[2]+page-1)//page+1)*page for alloc in allocations)
