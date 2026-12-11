import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pending
sys.modules['_forge_aimdo_pending']=pending
from grouped import GroupedPins
from test_pending import Event

class Stream:
    def synchronize(self): pass

class TestGrouped(unittest.TestCase):
    def setUp(self):
        self.events=[];self.unpinned=[];self.stream=Stream()
        def factory(stream):
            e=Event();self.events.append(e);return e
        self.q=GroupedPins(self.unpinned.append,factory,max_layers=3,group_bytes=32,max_batches=2,max_bytes=64)
    def put(self,n,size=8,stream=None):
        a=(None,n,size); self.q.prepare(stream or self.stream,a);self.q.append(a,(object(),));return a
    def test_group_one_event(self):
        a,b,c=[self.put(n) for n in range(3)]
        self.assertEqual(len(self.events),1)
        self.assertEqual(self.unpinned,[])
        self.q.drain();self.assertCountEqual(self.unpinned,[a,b,c])
    def test_partial_drain(self):
        a=self.put(1);self.q.drain();self.assertEqual(self.unpinned,[a]);self.assertEqual(len(self.events),1)
    def test_reuse(self):
        a=self.put(1);self.put(1);self.assertEqual(self.unpinned,[a]);self.q.drain();self.assertEqual(self.unpinned,[a,a])
    def test_stream_handoff(self):
        a=self.put(1);self.put(2,stream=Stream());self.assertEqual(self.unpinned,[a])
    def test_byte_bound(self):
        self.put(1,24);self.put(2,24);self.put(3,24)
        self.assertLessEqual(self.q.queue.bytes+self.q.size,64)
    def test_event_failure_retains_pin_on_sync_failure(self):
        a=self.put(1)
        def fail(*args): raise RuntimeError('cuda failure')
        self.q.event_factory=fail;self.stream.synchronize=fail
        with self.assertRaises(RuntimeError): self.q.drain()
        self.assertEqual(self.q.allocations,[a]);self.assertEqual(self.unpinned,[])

if __name__=='__main__': unittest.main()
