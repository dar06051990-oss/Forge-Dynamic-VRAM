"""Bounded AIMDO transfer ring. GPL-3.0-or-later.
Native host/VRAM buffers own external pointers; CUDA events guard their lifetime.
"""
import weakref
import torch
import psutil
from comfy_aimdo.host_buffer import HostBuffer
from comfy_aimdo.vram_buffer import VRAMBuffer
from comfy_aimdo.torch import hostbuf_to_tensor, aimdo_to_tensor
from _forge_aimdo_filebacking import copy_file

MIB=1024**2
CAP=256*MIB


def versions(sources):
    return tuple((name,weakref.ref(p),p._version) for name,p in sources.items())


def unchanged(saved,sources):
    return len(saved)==len(sources) and all(ref() is sources.get(name) and ref()._version==v for name,ref,v in saved)


class Slot:
    def __init__(self,device):
        self.device=device
        self.host=self.gpu=self.cpu_raw=self.gpu_raw=None
        self.fp8_merged=()
        self.capacity=0
        self.file_reads=0
        self.bounced_bytes=0
        self.bounces=0
        self.ready=self.done=None
        self.ticket=None
        self.refs=()
        self.in_use=False

    def available(self):
        return not self.in_use and (self.done is None or self.done.query()) and (self.ready is None or self.ready.query())

    def wait(self):
        if self.in_use:
            raise RuntimeError('AIMDO transfer slot still owned by an operator')
        if self.ready is not None:self.ready.synchronize()
        if self.done is not None:self.done.synchronize()
        self.ready=self.done=None
        self.ticket=None
        self.refs=()

    def ensure(self,size):
        if size<=self.capacity:return True
        size=(size+16*MIB-1)&~(16*MIB-1)
        if size>CAP or psutil.virtual_memory().available < size+1024*MIB:return False
        self.wait()
        # Grow on demand, drop the old views before their owners.
        self.cpu_raw=self.gpu_raw=None
        self.host=self.gpu=None
        self.capacity=0
        try:
            host=HostBuffer(size,0,size)
            gpu=VRAMBuffer(size,self.device.index)
            cpu_raw=hostbuf_to_tensor(host)
            gpu_raw=aimdo_to_tensor(gpu.get(size),self.device)
        except (RuntimeError,MemoryError):
            return False
        self.host,self.gpu,self.cpu_raw,self.gpu_raw=host,gpu,cpu_raw,gpu_raw
        self.capacity=size
        return True

    def stage(self,stream,key,geometry,size,sources,cache=None,priority=1,reuse_only=False):
        self.ticket=None
        self.refs=tuple(sources.values())
        with torch.cuda.stream(stream):
            item=None
            if cache is not None:
                if reuse_only:
                    item=cache.lookup(key,sources,unchanged,allow_unregistered=True)
                else:
                    item=cache.get(key,geometry,size,sources,versions,unchanged,gpu=self.gpu_raw,stream=stream,priority=priority)
            if item is not None:
                if not item['uploaded']:
                    # Chain all host-buffer readers, even if a VBAR fill used
                    # the compute stream instead of this transfer stream.
                    source=item['raw'][:size]
                    if not item.get('registered',True):
                        if item['event'] is not None:item['event'].synchronize()
                        self.cpu_raw[:size].copy_(source)
                        source=self.cpu_raw[:size]
                        self.bounced_bytes+=size
                        self.bounces+=1
                    elif item['event'] is not None:
                        stream.wait_event(item['event'])
                    self.gpu_raw[:size].copy_(source,non_blocking=True)
            else:
                for name,(offset,n,dt,shape) in geometry.items():
                    gpu=self.gpu_raw.narrow(0,offset,n).view(dt).view(shape)
                    # A cache miss is not a request to bypass the OS page cache.
                    # Fill the reusable pinned buffer from the mapped CPU view.
                    cpu=self.cpu_raw.narrow(0,offset,n).view(dt).view(shape)
                    # Under severe pressure avoid faulting an additional mapped
                    # CPU working set just to fill an already registered buffer.
                    # Keep the ordinary OS-cached path for warm/ample-RAM scans.
                    if (reuse_only or psutil.virtual_memory().available < 1024*MIB) and copy_file(sources[name],cpu,host=self.host,host_offset=offset,stream=stream,destination2=gpu):
                        self.file_reads+=1
                    else:
                        cpu.copy_(sources[name])
                        gpu.copy_(cpu,non_blocking=True)
            self.ready=torch.cuda.Event(enable_timing=False)
            self.ready.record(stream)
            if item is not None:item['event']=self.ready
        self.fp8_merged=item.get('fp8_merged',()) if item is not None else ()
        self.ticket=(key,versions(sources))

    def consume_parts(self,geometry):
        self.ticket=None
        self.in_use=True
        compute=torch.cuda.current_stream(self.device)
        compute.wait_event(self.ready)
        # ComfyUI interpret_gathered_like: expose typed views of the gathered
        # allocation, including every physical tensor in a packed weight.
        return {name:self.gpu_raw.narrow(0,offset,n).view(stored).view(shape)
                for name,(offset,n,stored,shape) in geometry.items()}

    def consume(self,geometry,dtypes):
        parts=self.consume_parts(geometry)
        return tuple(
            (parts[n] if dt is None or parts[n].dtype==dt else parts[n].to(dt)) if n in parts else None
            for n,dt in zip(('weight','bias'),dtypes))

    def finish(self):
        if self.in_use:
            self.done=torch.cuda.Event(enable_timing=False)
            try:self.done.record(torch.cuda.current_stream(self.device))
            except BaseException:
                torch.cuda.synchronize(self.device)
                self.done=None
                self.in_use=False
                raise
            self.in_use=False

    def close(self):
        self.wait()
        self.cpu_raw=self.gpu_raw=None
        self.host=self.gpu=None
        self.capacity=0


class TransferRing:
    def __init__(self,device,cache=None):
        self.cache=cache
        self.cache_priority=1
        self.reuse_only=False
        self.device=torch.device(device)
        if self.device.index is None:self.device=torch.device('cuda',torch.cuda.current_device())
        self.stream=torch.cuda.Stream(device=self.device)
        self.slots=[Slot(self.device),Slot(self.device)]
        self.copies=self.prefetches=self.prefetch_hits=self.promoted=self.direct=self.bytes=0
        self.resident_file_reads=self.resident_cache_hits=0
        self.speculative_bytes=self.unused_bytes=self.resident_fill_bytes=0
        self.peak_workspace=0
        self.reserved=0

    def reserve(self,size):
        # Reserve bounded transfer workspaces at a safe phase boundary, before
        # mapped weights have faulted most of physical RAM into the process.
        if not 0<size<=CAP:return 0
        count=0
        for slot in self.slots:
            if slot.ensure(size):count+=1
        self.reserved=sum(slot.capacity for slot in self.slots)
        self.peak_workspace=max(self.peak_workspace,self.reserved)
        return count

    def remember_fp8(self,key,sources,name,geometry,result):
        """Reuse matching prepared ranges without allocating a second host cache."""
        module=self.cache.modules.get(key) if self.cache is not None else None
        if module is None:
            return
        offset,n,dtype,shape=geometry
        stream=torch.cuda.current_stream(self.device)
        for subset in ('weights','weights-loaded'):
            item=module._pins.get(subset)
            if not item or not item.get('registered') or not unchanged(item.get('versions',()),sources):
                continue
            processed=item.get('fp8_merged',())
            if name in processed:
                continue
            # A prefetch can still be reading the base bytes on another stream.
            # Subsequent host readers and pool reclamation wait on this write.
            try:
                if item.get('event') is not None:
                    stream.wait_event(item['event'])
                dest=item['raw'].narrow(0,offset,n).view(dtype).view(shape)
                dest.copy_(result,non_blocking=True)
                item['event']=stream.record_event()
                item['fp8_merged']=(*processed,name)
            except BaseException:
                item.pop('versions',None)
                stream.synchronize()
                raise

    def copy_resident(self,key,geometry,sources,views,stale,cold):
        # Adapt ComfyUI cast_to_gathered: use existing pin first, then native
        # file slice for a cold, file-backed VBAR fill. Do not populate the
        # persistent host cache with already resident weights just for this.
        self.resident_fill_bytes+=sum(geometry[name][1] for name in stale)
        stream=torch.cuda.current_stream(self.device)
        # A one-pass encoder refill can read the existing pageable preparation.
        # Do not unregister denoiser buffers merely to register this copy.
        item=self.cache.lookup(key,sources,unchanged,allow_unregistered=self.cache_priority==0) if self.cache is not None else None
        if item is None and self.cache is not None and not cold and not self.reuse_only:
            size=max(offset+((n+511)&~511) for offset,n,_,_ in geometry.values())
            # A second host copy of resident data is optional. Do not evict a
            # prepared weight or its registration just to create this duplicate.
            if self.cache.can_duplicate_resident(size):
                item=self.cache.get(key,geometry,size,sources,versions,unchanged,subset='weights-loaded')
        if item is not None:
            if item['event'] is not None:stream.wait_event(item['event'])
            try:
                for name in stale:
                    offset,n,dt,shape=geometry[name]
                    views[name].copy_(item['raw'].narrow(0,offset,n).view(dt).view(shape),non_blocking=True)
                self.resident_cache_hits+=1
                event=torch.cuda.Event(enable_timing=False);event.record(stream)
                item['event']=event
            except BaseException:
                stream.synchronize()
                raise
            return item.get('fp8_merged',())
        for name in stale:
            src=sources[name]
            if (self.reuse_only or name in cold) and copy_file(src,views[name],stream=stream):
                self.resident_file_reads+=1
            else:
                views[name].copy_(src,non_blocking=src.is_pinned())

    def discard(self,key):
        # A speculative transfer for a different actual next layer may finish,
        # but cannot be consumed by that layer.
        for s in self.slots:
            if s.ticket is not None and s.ticket[0]!=key:self.cancel(s)

    def find(self,key,sources):
        for s in self.slots:
            if s.ticket is not None and s.ticket[0]==key:
                if unchanged(s.ticket[1],sources):return s
                self.cancel(s)
        return None

    def stage(self,key,geometry,size,sources,speculative=False):
        if size>CAP:return None
        if self.find(key,sources) is not None:return None
        slots=[s for s in self.slots if not s.in_use and s.ticket is None]
        if not slots:return None
        available=[s for s in slots if s.available()]
        if speculative and not available:return None
        s=min(available or slots,key=lambda s: (s.capacity<size, s.capacity))
        s.wait()
        if not s.ensure(size):return None
        try:s.stage(self.stream,key,geometry,size,sources,self.cache,self.cache_priority,self.reuse_only)
        except BaseException:
            self.stream.synchronize()
            raise
        self.copies+=1;self.bytes+=size
        self.peak_workspace=max(self.peak_workspace,sum(slot.capacity for slot in self.slots))
        s.speculative_size=size if speculative else 0
        if speculative:
            self.prefetches+=1
            self.speculative_bytes+=size
        return s

    def cancel(self,slot):
        if slot is not None and slot.ticket is not None:
            self.unused_bytes+=slot.speculative_size
            slot.ticket=None

    def close(self):
        for s in self.slots:
            self.cancel(s)
            s.close()

    def stats(self):
        return f'HostBuffer/VRAMBuffer copies={self.copies}, prefetch={self.prefetches}, prefetch_hits={self.prefetch_hits}, promoted={self.promoted}, direct={self.direct}, transferred={self.bytes/MIB:.1f} MiB, file_reads={sum(s.file_reads for s in self.slots)}, resident_file_reads={self.resident_file_reads}, resident_cache_hits={self.resident_cache_hits}, speculative={self.speculative_bytes/MIB:.1f} MiB, unused_speculative={self.unused_bytes/MIB:.1f} MiB, ring_bounces={sum(s.bounces for s in self.slots)}/{sum(s.bounced_bytes for s in self.slots)/MIB:.1f} MiB, resident_H2D={self.resident_fill_bytes/MIB:.1f} MiB, peak_ring_host={self.peak_workspace/MIB:.1f} MiB, peak_ring_device={self.peak_workspace/MIB:.1f} MiB'
