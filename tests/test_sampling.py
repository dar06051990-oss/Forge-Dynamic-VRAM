import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sampling import SamplingMemory
from unittest.mock import Mock

class TestSampling(unittest.TestCase):
    def test_only_sampler_estimate(self):
        mm=SimpleNamespace(get_free_memory=lambda d,t=False: (100,10) if t else 100,get_total_memory=lambda d:1000)
        pending=Mock(items=False)
        proxy=SamplingMemory(mm,lambda i:400,pending)
        self.assertEqual(proxy.get_free_memory(torch.device('cuda:0')),500)
        self.assertEqual(proxy.get_free_memory(torch.device('cpu')),100)
        self.assertEqual(proxy.get_free_memory(torch.device('cuda:0'),True),(100,10))
        self.assertEqual(mm.get_free_memory(torch.device('cuda:0')),100)
        pending.drain.assert_not_called()

    def test_analysis_runs_after_release_only_for_cuda_estimates(self):
        order=[]
        pending=SimpleNamespace(items=True,drain=lambda:order.append("drain"))
        mm=SimpleNamespace(get_free_memory=lambda d,t:100,get_total_memory=lambda d:1000)
        proxy=SamplingMemory(mm,lambda i:order.append(("analyze",i)) or 2000,pending)
        proxy.get_free_memory(torch.device("cpu"))
        proxy.get_free_memory(torch.device("cuda:0"),True)
        self.assertEqual(order,[])
        self.assertEqual(proxy.get_free_memory(torch.device("cuda:0")),1000)
        self.assertEqual(order,["drain",("analyze",0)])

    def test_shared_page_in_queued_and_unflushed_groups(self):
        import pending
        sys.modules["_forge_aimdo_pending"] = pending
        from grouped import GroupedPins

        # The last two ranges share a 32 MiB page across a group boundary.
        mib = 1024**2
        ranges = [(None, 0, 4*mib), (None, 4*mib, 6*mib), (None, 10*mib, 25*mib)]
        events = []
        released = []

        def record(stream):
            event = Mock()
            event.query.return_value = False
            events.append(event)
            return event

        def release(alloc):
            event = events[0 if alloc in ranges[:2] else 1]
            event.synchronize.assert_called_once_with()
            released.append(alloc)

        def analyze(device):
            self.assertCountEqual(released, ranges)
            self.assertFalse(groups.items)
            return 64*mib

        groups = GroupedPins(release, record, max_layers=2)
        stream = object()
        for alloc in ranges:
            groups.prepare(stream, alloc)
            groups.append(alloc, ())
        self.assertEqual(len(events), 1)
        self.assertFalse(released)
        mm = SimpleNamespace(get_free_memory=lambda d,t:0, get_total_memory=lambda d:512*mib)
        proxy = SamplingMemory(mm, analyze, groups)
        self.assertEqual(proxy.get_free_memory(torch.device("cuda:0")), 64*mib)
        self.assertEqual(len(events), 2)
        self.assertEqual(groups.queue.bytes, 0)

    def test_cuda_failure_does_not_analyze_leased_pages(self):
        pending=Mock(items=True)
        pending.drain.side_effect=RuntimeError("event failed")
        analyze=Mock()
        proxy=SamplingMemory(Mock(),analyze,pending)
        with self.assertRaisesRegex(RuntimeError,"event failed"):
            proxy.get_free_memory(torch.device("cuda:0"))
        analyze.assert_not_called()
