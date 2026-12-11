import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sampling import SamplingMemory,pending_bound

class TestSampling(unittest.TestCase):
    def test_only_sampler_estimate(self):
        mm=SimpleNamespace(get_free_memory=lambda d,t=False: (100,10) if t else 100,get_total_memory=lambda d:1000)
        proxy=SamplingMemory(mm,lambda i:500,lambda:100)
        self.assertEqual(proxy.get_free_memory(torch.device('cuda:0')),500)
        self.assertEqual(proxy.get_free_memory(torch.device('cpu')),100)
        self.assertEqual(proxy.get_free_memory(torch.device('cuda:0'),True),(100,10))
        self.assertEqual(mm.get_free_memory(torch.device('cuda:0')),100)
    def test_cap_and_pin_bound(self):
        mm=SimpleNamespace(get_free_memory=lambda d,t=False:100,get_total_memory=lambda d:1000)
        proxy=SamplingMemory(mm,lambda i:2000,lambda:0)
        self.assertEqual(proxy.get_free_memory(torch.device('cuda:0')),1000)
        page=32*1024**2
        p=SimpleNamespace(allocations=[(None,0,page)],queue=SimpleNamespace(items=[(None,[(None,0,page+1)],None,0)]))
        self.assertEqual(pending_bound(p),5*page)
