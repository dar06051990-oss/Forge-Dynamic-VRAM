"""CPU tests for the NF4 adapter; no CUDA/bitsandbytes required."""
import importlib.util
import pathlib
import types
import unittest
import torch

spec=importlib.util.spec_from_file_location('nf4_adapter',pathlib.Path(__file__).parents[1]/'bnb_nf4.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class NF4Tests(unittest.TestCase):
    def weight(self,nested=True):
        w=torch.nn.Parameter(torch.arange(32,dtype=torch.uint8).reshape(32,1),requires_grad=False)
        w.bnb_quantized=True
        s=types.SimpleNamespace(shape=(8,8),dtype=torch.float16,quant_type='nf4',
            absmax=torch.ones(1),code=torch.arange(16,dtype=torch.float32),nested=nested)
        if nested:
            s.offset=torch.tensor(0.5)
            s.state2=types.SimpleNamespace(absmax=torch.ones(1),code=torch.arange(256,dtype=torch.float32),nested=False)
        w.quant_state=s
        return w

    def test_components_and_nested_state(self):
        w=self.weight()
        p=m.bnb_components(w)
        self.assertEqual(len(p),6)
        self.assertEqual(p['weight'].data_ptr(),w.data_ptr())
        self.assertEqual(p['weight'].dtype,torch.uint8)
        q={k:v.clone() for k,v in p.items()}
        s=m.rebuild_state(w.quant_state,q)
        self.assertIsNot(s,w.quant_state)
        self.assertIsNot(s.state2,w.quant_state.state2)
        self.assertIs(s.state2.code,q['bnb:code2'])
        self.assertIs(s.offset,q['bnb:offset'])
        self.assertEqual(s.shape,w.quant_state.shape)
        self.assertIsNot(s.absmax,w.quant_state.absmax)

    def test_unnested(self):
        w=self.weight(False)
        p=m.bnb_components(w)
        self.assertEqual(set(p),{'weight','bnb:absmax','bnb:code'})
        self.assertFalse(m.rebuild_state(w.quant_state,p).nested)

    def test_reject_other_format(self):
        w=self.weight()
        w.quant_state.quant_type='fp4'
        with self.assertRaises(ValueError):m.bnb_components(w)
        w.quant_state.quant_type='nf4'
        w.bnb_quantized=False
        with self.assertRaises(ValueError):m.bnb_components(w)

if __name__=='__main__':unittest.main()
