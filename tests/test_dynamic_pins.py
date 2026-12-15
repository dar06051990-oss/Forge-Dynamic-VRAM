import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import filebacking
sys.modules['_forge_aimdo_filebacking']=filebacking
from dynamic_pins import DynamicPins

GIB=1024**3


class DynamicPinTests(unittest.TestCase):
    def test_optional_resident_copy_needs_both_existing_budgets(self):
        manager=self.manager
        manager.max_registered=12*GIB
        manager.TOTAL_PINNED_MEMORY=11*GIB
        with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=16*GIB)):
            self.assertTrue(manager.can_duplicate_resident(GIB))
            self.assertFalse(manager.can_duplicate_resident(2*GIB))
        with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=GIB)):
            self.assertFalse(manager.can_duplicate_resident(GIB))
    def setUp(self):
        self.manager=DynamicPins()
        self.root=torch.nn.Module()
        self.device=torch.device('cuda:0')
        self.state=self.manager.bind(self.root,self.device,range(12),12*GIB)
        runtime=patch('torch.cuda.cudart',return_value=SimpleNamespace(cudaHostUnregister=lambda address:0))
        runtime.start()
        self.addCleanup(runtime.stop)
        self.addCleanup(self.manager.release,self.root,self.device)

    def test_failed_registration_releases_view_then_retries(self):
        import weakref
        from dynamic_pins import pin_memory, get_pin
        manager = self.manager
        module = self.state.modules[0]
        pool = SimpleNamespace(size=0)
        pool.extend = lambda size, register: setattr(pool, "size", pool.size + size)
        refs = []
        class Buffer:
            def __getitem__(self, selection):
                view = torch.zeros(selection.stop - selection.start, dtype=torch.uint8)
                refs.append(weakref.ref(view))
                return view
        def truncate(offset, do_unregister):
            if len(refs) == 1:
                self.assertIsNone(refs[-1]())
            self.assertFalse(do_unregister)
            pool.size = offset
        pool.truncate = truncate
        self.state.pools["weights"] = (pool, [], [-1], [0], [0], {})
        with (patch("comfy_aimdo.torch.hostbuf_to_tensor", return_value=Buffer()),
              patch.object(manager, "discard_cuda_async_error") as discard,
              patch.object(manager, "ensure_pin_budget", return_value=True),
              patch.object(torch.cuda.cudart(), "cudaHostRegister", create=True, side_effect=[1, 0, 0]) as register):
            self.assertTrue(pin_memory(module, size=256))
            discard.assert_called_once()
            self.assertEqual(register.call_count, 2)
            self.assertEqual(manager.TOTAL_PINNED_MEMORY, 256)
            pin = get_pin(module)
            self.assertIs(pin, refs[-1]())
            self.assertEqual(self.state.reclaim(256, ["weights"], True), 256)
            self.assertEqual(manager.TOTAL_PINNED_MEMORY, 0)
            self.assertIs(get_pin(module), pin)
            self.assertEqual(register.call_count, 3)
            self.assertEqual(manager.TOTAL_PINNED_MEMORY, 256)
            del pin
        manager.release(self.root, self.device)
        self.assertEqual((manager.bytes, manager.TOTAL_PINNED_MEMORY), (0, 0))

    def test_windows_paging_counter_unavailable(self):
        manager=self.manager
        manager.headroom=2*GIB
        with (patch('dynamic_pins.os.name','nt'),
              patch('psutil.virtual_memory',return_value=SimpleNamespace(available=GIB)),
              patch('psutil.swap_memory',side_effect=RuntimeError('PdhAddEnglishCounterW failed')),
              patch.object(manager,'free_pins') as free):
            manager.boundary_pressure()
            free.assert_called_once_with(GIB+GIB//2,reason='boundary_pressure')

    def virtual_weights(self):
        pool=SimpleNamespace(size=12*GIB)
        pool.truncate=lambda offset,do_unregister: setattr(pool,'size',offset)
        stack=[]
        for key,module in self.state.modules.items():
            raw=SimpleNamespace(nbytes=GIB,data_ptr=lambda:1)
            module._pins['weights']=dict(pin=raw,registered=True,balancer_priority=key,
                                         balancer_entry=[0,0,module],stack_index=key)
            stack.append((module,key*GIB))
        self.state.pools['weights']=(pool,stack,[11],[12*GIB],[12],{})
        self.manager.TOTAL_PINNED_MEMORY=12*GIB

    def test_registration_pressure_preserves_prepared_data(self):
        self.virtual_weights()
        with self.manager.generation([self.root]):
            self.assertTrue(self.manager.free_registrations(GIB))
            self.assertEqual(self.manager.bytes,12*GIB)
            self.assertEqual(self.manager.TOTAL_PINNED_MEMORY,9*GIB)

    def test_active_krea_and_immediate_recovery(self):
        self.virtual_weights()
        with self.manager.generation([self.root]):
            self.manager.activate({id(self.root)},self.device)
            with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=GIB)):
                self.assertFalse(self.manager.ensure_pin_budget(GIB))
            self.assertEqual(self.manager.bytes,12*GIB)
            self.manager.activate(set(),self.device)
            self.assertEqual(self.manager.free_pins(GIB),GIB)
            with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=22*GIB)):
                self.assertTrue(self.manager.ensure_pin_budget(GIB))

    def test_nested_exception_restores_outer_activity(self):
        child=torch.nn.Module()
        with self.manager.generation([self.root],lambda:self.root):
            self.manager.activate({id(self.root)},self.device)
            with self.assertRaises(InterruptedError),self.manager.generation([child],lambda:child):
                self.assertIs(self.manager.denoisers[-1](),child)
                other=self.manager.bind(child,self.device,[],GIB)
                self.manager.activate({id(child)},self.device)
                self.assertTrue(self.state.current_prompt)
                self.assertFalse(self.state.active)
                raise InterruptedError()
            self.assertTrue(self.state.active)
            self.assertIs(self.manager.denoisers[-1](),self.root)
            self.assertFalse(other.active)
        self.assertFalse(self.state.current_prompt)
        self.assertFalse(self.state.active)
        self.assertEqual(self.manager.denoisers,[])
        self.manager.release(child,self.device)
