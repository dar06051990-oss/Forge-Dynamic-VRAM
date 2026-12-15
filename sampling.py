"""Sampler-only dynamic memory estimate; do not alter global physical VRAM reporting."""

class SamplingMemory:
    def __init__(self,mm,analyze,pending):
        object.__setattr__(self,'_mm',mm)
        object.__setattr__(self,'_analyze',analyze)
        object.__setattr__(self,'_pending',pending)

    def __getattr__(self,name):
        return getattr(self._mm,name)

    def __setattr__(self,name,value):
        setattr(self._mm,name,value)

    def get_free_memory(self,dev=None,torch_free_too=False):
        if torch_free_too or getattr(dev,'type',None)!='cuda':
            return self._mm.get_free_memory(dev,torch_free_too)
        # AIMDO analyzes all resident pages, including those still leased.
        # Finish the previous forward's last group before estimating the next
        # batch. Wait only for its recorded events, never the whole device.
        if self._pending.items:
            self._pending.drain()
        physical=self._mm.get_free_memory(dev,False)
        return min(self._mm.get_total_memory(dev),physical+self._analyze(dev.index))
