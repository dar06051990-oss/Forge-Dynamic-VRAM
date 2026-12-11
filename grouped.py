"""Bounded groups of CUDA leases; all share a single compute stream.
No external pointer is released until the recorded event completes.
GPL-3.0-or-later.
"""
from _forge_aimdo_pending import PendingPins

class GroupedPins:
    def __init__(self, unpin, event_factory, max_layers=8, group_bytes=128*1024**2,
                 max_batches=8, max_bytes=512*1024**2):
        self.queue = PendingPins(unpin, max_batches, max_bytes)
        self.unpin = unpin
        self.event_factory = event_factory
        self.max_layers = max_layers
        self.group_bytes = group_bytes
        self.allocations = []
        self.refs = []
        self.size = 0
        self.stream = None
        self.events = 0
        self.layers = 0

    @property
    def items(self):
        return bool(self.allocations or self.queue.items)

    @property
    def waits(self):
        return self.queue.waits

    @property
    def peak(self):
        return self.queue.peak

    def flush(self):
        if not self.allocations:
            return
        # On record failure retain ownership until a successful sync.
        try:
            event = self.event_factory(self.stream)
        except BaseException:
            self.stream.synchronize()
            while self.allocations:
                self.unpin(self.allocations[-1])
                self.allocations.pop()
            self.refs.clear()
            self.size = 0
            raise
        self.queue.append(event,self.allocations,self.refs)
        self.events += 1
        self.allocations.clear()
        self.refs.clear()
        self.size = 0

    def drain(self):
        self.flush()
        self.queue.drain()

    def prepare(self, stream, alloc):
        size = alloc[2]
        if self.stream is not None and stream != self.stream:
            self.drain()
        self.stream = stream
        # Keep the existing conservative rule for reuse of an allocation.
        if alloc in self.allocations or any(alloc in a for _,a,_,_ in self.queue.items):
            self.drain()
        if self.allocations and (len(self.allocations)>=self.max_layers or self.size+size>self.group_bytes
                or self.queue.bytes+self.size+size>self.queue.max_bytes):
            self.flush()
        if not self.allocations:
            self.queue.reserve(size)

    def append(self, alloc, refs):
        self.allocations.append(alloc)
        self.refs.extend(refs)
        self.size += alloc[2]
        self.layers += 1
        if len(self.allocations)>=self.max_layers or self.size>=self.group_bytes:
            self.flush()
