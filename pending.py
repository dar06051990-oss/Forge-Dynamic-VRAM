"""Bounded deferred VBAR unpin queue. Events must complete before unpin."""
from collections import deque


class PendingPins:
    def __init__(self, unpin, max_batches=8, max_bytes=512*1024**2):
        self.unpin = unpin
        self.max_batches = max_batches
        self.max_bytes = max_bytes
        self.items = deque()
        self.bytes = 0
        self.waits = 0
        self.peak = 0

    def _finish(self, wait):
        event, allocations, refs, size = self.items[0]
        if wait:
            event.synchronize()
            self.waits += 1
        elif not event.query():
            return False
        # Keep tensors alive until event completion, and only then unpin.
        while allocations:
            self.unpin(allocations[-1])
            allocations.pop()
        self.items.popleft()
        self.bytes -= size
        return True

    def reap(self):
        while self.items and self._finish(False):
            pass

    def drain(self):
        while self.items:
            self._finish(True)

    def reserve(self, size):
        self.reap()
        while self.items and (len(self.items) >= self.max_batches or self.bytes + size > self.max_bytes):
            self._finish(True)

    def append(self, event, allocations, refs):
        size = sum(a[2] for a in allocations)
        self.items.append((event, list(allocations), tuple(refs), size))
        self.bytes += size
        self.peak = max(self.peak, len(self.items))
