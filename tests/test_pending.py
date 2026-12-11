import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pending import PendingPins

class Event:
    def __init__(self,ready=False): self.ready=ready; self.waits=0
    def query(self): return self.ready
    def synchronize(self): self.waits+=1; self.ready=True

class TestQueue(unittest.TestCase):
    def setUp(self):
        self.unpinned=[]
        self.q=PendingPins(self.unpinned.append,max_batches=2,max_bytes=16)
    def put(self,n,ready=False,size=8):
        e=Event(ready); self.q.append(e,[(None,n,size)],(object(),)); return e
    def test_incomplete(self):
        e=self.put(1); self.q.reap(); self.assertEqual(self.unpinned,[])
        e.ready=True; self.q.reap(); self.assertEqual(self.unpinned,[(None,1,8)])
        self.assertEqual(self.q.bytes,0)
    def test_limits(self):
        e=self.put(1); self.put(2); self.q.reserve(8)
        self.assertEqual(e.waits,1); self.assertEqual(len(self.q.items),1)
        self.assertEqual(self.q.bytes,8)
    def test_drain(self):
        self.put(1); self.put(2); self.q.drain(); self.assertEqual(len(self.unpinned),2)
        self.assertEqual(self.q.bytes,0)
    def test_error_no_unpin(self):
        e=self.put(1)
        def fail(): raise RuntimeError('CUDA failure')
        e.synchronize=fail
        with self.assertRaises(RuntimeError): self.q.drain()
        self.assertEqual(self.unpinned,[]); self.assertEqual(len(self.q.items),1)
    def test_large_group(self):
        self.put(1); self.q.reserve(32); self.assertEqual(len(self.q.items),0)

if __name__=='__main__': unittest.main()
