"""Pressure-aware pinned CPU weight cache for the AIMDO transfer ring."""
from collections import OrderedDict
from time import monotonic
import json
import os
from pathlib import Path
from time import time_ns
import psutil
import torch
from comfy_aimdo.host_buffer import HostBuffer
from comfy_aimdo.torch import hostbuf_to_tensor
from _forge_aimdo_filebacking import copy_file, provenance

MIB=1024**2
HEADROOM=3072*MIB
PHASE_LOW=3072*MIB
PHASE_TARGET=4096*MIB
AUX_LIMIT=1024*MIB
ACTIVE_LOW=2048*MIB
ACTIVE_TARGET=3072*MIB
PRESSURE_INTERVAL=32
TRIM_STEP=256*MIB
EMERGENCY=512*MIB

class PinCache:
    def __init__(self):
        self.trace_stream=None
        self.phase=0
        self.min_available=None
        self.layer_owners={}
        self.active_keys=set()
        self.next_trim=0.0
        self.reclaimed=0
        self.entries=OrderedDict()
        self.bytes=0
        self.limit=max(0,int(psutil.virtual_memory().total*.40)-512*MIB)
        self.hits=self.loads=self.evictions=self.file_reads=0
        self.aux_bytes=0
        self.pressure_evictions=0
        self.pressure_cap=None
        self.pressure_ticks=0
        self.active_pressure_checks=0

    def start_trace(self):
        path=Path(__file__).with_name(f'baseline-v018-{os.getpid()}-{time_ns()}.jsonl')
        try:
            self.trace_stream=path.open('x',encoding='utf8')
        except OSError as exc:
            print(f'[Forge Dynamic VRAM] Baseline trace unavailable: {exc}')
            return
        print(f'[Forge Dynamic VRAM] Baseline trace: {path}')
        self.trace('start',flush=True)

    def trace(self,event,flush=False,**fields):
        if self.trace_stream is None:
            return
        data=dict(event=event,t=monotonic(),phase=self.phase,cache=self.bytes,
                  limit=self.effective_limit(),loads=self.loads,hits=self.hits,
                  reclaimed=self.reclaimed,cache_file_reads=self.file_reads,**fields)
        try:
            self.trace_stream.write(json.dumps(data)+'\n')
            if flush:
                self.trace_stream.flush()
        except OSError as exc:
            self.trace_stream=None
            print(f'[Forge Dynamic VRAM] Baseline trace stopped: {exc}')

    def remove(self,key,reason='pressure'):
        item=self.entries[key]
        # Only the transfer stream reads this host storage. Retain owner until
        # the last H2D event is complete; no compute references host bytes.
        if item['event'] is not None:item['event'].synchronize()
        self.entries.pop(key)
        self.bytes-=item['size'];self.evictions+=1
        if item.get('priority',1)==0:self.aux_bytes-=item['size']
        self.trace('remove',reason=reason,key=key,owner=item.get('model'),size=item['size'],
                   before=self.bytes+item['size'],active=key in self.active_keys)

    def eviction_key(self):
        return min(self.entries, key=lambda k: (k in self.active_keys,
                                                self.entries[k].get('priority',1)))

    def effective_limit(self):
        return self.limit if self.pressure_cap is None else min(self.limit,self.pressure_cap)

    def trim(self,needed=0,phase=False,active=False):
        # ComfyUI ensure_pin_budget / free_pins: reclaim the RAM shortfall
        # plus hysteresis. Bound the pass by bytes actually evicted: Windows
        # memory counters may not immediately reflect released registrations.
        available=psutil.virtual_memory().available
        self.min_available=available if self.min_available is None else min(available,self.min_available)
        old_limit=self.effective_limit()
        low=PHASE_LOW if phase else ACTIVE_LOW if active else 1024*MIB
        target=(PHASE_TARGET if phase else ACTIVE_TARGET if active else HEADROOM)+needed
        now=monotonic()
        if self.pressure_cap is not None and (phase or active) and now>=self.next_trim and available>PHASE_TARGET:
            self.pressure_cap=min(self.limit,self.pressure_cap+min(TRIM_STEP,available-PHASE_TARGET))
            if self.pressure_cap==self.limit:
                self.pressure_cap=None
            self.next_trim=now+1.0
        shortage=max(0,target-available) if available<low+needed else 0
        if available>=EMERGENCY:
            shortage=min(shortage,TRIM_STEP) if now>=self.next_trim else 0
        before=self.bytes
        while self.entries and (self.bytes+needed>self.limit or (
                before-self.bytes<shortage and psutil.virtual_memory().available<target)):
            self.remove(self.eviction_key())
            self.pressure_evictions+=1
        if shortage and self.bytes<before:
            # Avoid immediately re-registering the freed RAM on the next
            # layer of the same sequential scan. Recover at a roomy phase.
            self.next_trim=now+1.0
            self.reclaimed+=before-self.bytes
            self.pressure_cap=self.bytes if self.pressure_cap is None else min(self.pressure_cap,self.bytes)

        if self.bytes!=before or old_limit!=self.effective_limit():
            self.trace('trim',available=available,before=before,old_limit=old_limit,
                       phase_check=phase,active_check=active,target=target,shortage=shortage)

    def check_active_pressure(self):
        self.pressure_ticks+=1
        if self.pressure_ticks % PRESSURE_INTERVAL==0:
            self.active_pressure_checks+=1
            self.trim(active=True)

    def lookup(self,key,sources,unchanged):
        item=self.entries.get(key)
        if item is not None and unchanged(item['versions'],sources):
            self.entries.move_to_end(key);self.hits+=1;item['uploaded']=False;return item
        if item is not None:self.remove(key,'invalidated')
        return None

    def get(self,key,geometry,size,sources,versions,unchanged,gpu=None,stream=None,priority=1):
        self.check_active_pressure()
        item=self.lookup(key,sources,unchanged)
        if item is not None:return item
        # Do not pin an entire checkpoint. Grow only on actual misses and
        # reserve room for Windows and the transfer ring.
        # Sequential scans larger than the cache must not evict every warm
        # entry on every denoise step. Admit until full, reclaim on pressure.
        limit=self.effective_limit()
        if size>limit or psutil.virtual_memory().available<HEADROOM+size:return None
        if priority==0 and self.aux_bytes+size>min(AUX_LIMIT,limit):return None
        # Do not keep a second persistent copy of anonymous/converted weights.
        physical=sum(p.numel()*p.element_size() for p in sources.values())
        mapped=sum(p.numel()*p.element_size() for p in sources.values() if provenance(p) is not None)
        # ComfyUI gathers each tensor independently; a converted tiny scale
        # should not prevent pinning a much larger file-backed packed weight.
        if not physical or mapped*10<physical*9:return None
        # Diffusion may reclaim auxiliary pins when the total cap is reached;
        # never cycle through its own warm weights during a sequential scan.
        while self.entries and self.bytes+size>limit:
            victim=self.eviction_key()
            if (victim in self.active_keys, self.entries[victim]['priority']) >= (key in self.active_keys, priority):
                return None
            self.remove(victim,'admission')
        if self.bytes+size>limit:return None
        try:
            owner=HostBuffer(size,0,size)
            raw=hostbuf_to_tensor(owner)
        except (RuntimeError,MemoryError):return None
        try:
            for name,(offset,n,dt,shape) in geometry.items():
                dest=raw.narrow(0,offset,n).view(dt).view(shape)
                dest2=gpu.narrow(0,offset,n).view(dt).view(shape) if gpu is not None else None
                if copy_file(sources[name],dest,host=owner,host_offset=offset,stream=stream,destination2=dest2):
                    self.file_reads+=1
                else:
                    dest.copy_(sources[name])
                    if dest2 is not None:dest2.copy_(dest,non_blocking=True)
        except BaseException:
            # Native reader can enqueue a DMA before reporting an error.
            # Synchronize before the new pinned allocation loses its owner.
            if stream is not None:stream.synchronize()
            raise
        item={'model':self.layer_owners.get(key),'owner':owner,'raw':raw,'size':size,'versions':versions(sources),'event':None,'uploaded':gpu is not None,'priority':priority}
        self.entries[key]=item;self.bytes+=size;self.loads+=1
        self.trace('admit',key=key,owner=item['model'],size=size,before=self.bytes-size)
        if priority==0:self.aux_bytes+=size
        return item

    def discard_keys(self, keys):
        """Retire only pins owned by the model being unloaded."""
        for key in keys:
            if key in self.entries:self.remove(key,'release')
            self.layer_owners.pop(key,None)

    def clear(self):
        while self.entries:self.remove(next(iter(self.entries)),'full_clear')
        self.pressure_cap=None
        self.pressure_ticks=0
        self.next_trim=0.0
        self.active_keys.clear()

    def stats(self):
        mem=psutil.virtual_memory()
        rss=psutil.Process().memory_info().rss
        active=sum(v['size'] for k,v in self.entries.items() if k in self.active_keys)
        return (f'RAM available={mem.available/MIB:.0f}/{mem.total/MIB:.0f} MiB, process RSS={rss/MIB:.0f} MiB; '
                f'active pins={active/MIB:.1f} MiB, pressure reclaimed={self.reclaimed/MIB:.1f} MiB; '
                f'Pinned cache: {self.bytes/MIB:.1f}/{self.limit/MIB:.1f} MiB; hits={self.hits}, loads={self.loads}, evictions={self.evictions}, file_reads={self.file_reads}; auxiliary={self.aux_bytes/MIB:.1f} MiB; pressure_evictions={self.pressure_evictions}; active_pressure_checks={self.active_pressure_checks}; effective_limit={self.effective_limit()/MIB:.1f} MiB')
