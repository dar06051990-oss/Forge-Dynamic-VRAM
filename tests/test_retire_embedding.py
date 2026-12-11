import ast
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from weights import move_fixed_to_cpu, embedding_forward_bridge, install_embedding_bridge


class TestRetirement(unittest.TestCase):
    def test_cpu_inference_parameters_and_buffers_not_rewrapped(self):
        with torch.inference_mode():
            model=torch.nn.Embedding(128,32)
            model.register_buffer('scale',torch.ones(1))
        w,b=model.weight,model.scale
        with patch.object(model,'_apply',side_effect=AssertionError('mass _apply forbidden')):
            with torch.inference_mode():
                self.assertEqual(move_fixed_to_cpu(model),0)
        self.assertIs(model.weight,w)
        self.assertIs(model.scale,b)
        self.assertTrue(w.is_inference())

    def test_cpu_parameter_subclass_identity(self):
        class Packed(torch.nn.Parameter): pass
        m=torch.nn.Module()
        p=Packed(torch.ones(8),requires_grad=False)
        m.register_parameter('weight',p)
        with patch.object(m,'to',side_effect=AssertionError('native to forbidden')):
            self.assertEqual(move_fixed_to_cpu(m),0)
        self.assertIs(m.weight,p)

    def test_fixed_parameter_and_buffer_only_and_ties(self):
        # Meta stands in for GPU storage; .to is mocked because this runner has no CUDA.
        with torch.inference_mode():
            m=torch.nn.Module()
            m.a=torch.nn.Module();m.b=torch.nn.Module()
            p=torch.nn.Parameter(torch.empty(4,device='meta'),requires_grad=False)
            m.a.register_parameter('weight',p);m.b.register_parameter('weight',p)
            m.register_buffer('buf',torch.empty(4,device='meta'))
            m.register_parameter('cpu_weight',torch.nn.Parameter(torch.ones(4),requires_grad=False))
        original=m.cpu_weight
        calls=[]
        def to(t,*args,**kwargs):
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertEqual(kwargs.get('device'),'cpu')
            calls.append(t)
            return torch.ones(t.shape,dtype=t.dtype)
        with patch.object(torch.Tensor,'to',to),torch.inference_mode():
            self.assertEqual(move_fixed_to_cpu(m),2)
        self.assertEqual(len(calls),2)
        self.assertIs(m.a.weight,m.b.weight)
        self.assertIs(m.cpu_weight,original)
        self.assertFalse(m.a.weight.is_inference())
        self.assertFalse(m.buf.is_inference())

    def test_retire_releases_then_moves_fixed(self):
        root=torch.nn.Embedding(2,2)
        p=type('Patcher',(),{})();p.model=root;p.offload_device=torch.device('cpu');p.current_device=torch.device('cuda:0')
        calls=[]
        path=Path(__file__).resolve().parents[1]/'runtime.py'
        fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='retire')
        ns={'release':lambda m:calls.append(('release',m)), 'move_fixed_to_cpu':lambda m:calls.append(('fixed',m)) or 0}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
        with patch.object(root,'to',side_effect=AssertionError('native to forbidden')):
            ns['retire'](p)
        self.assertEqual(calls,[('release',root),('fixed',root)])
        self.assertEqual(p.current_device,p.offload_device)


class TestEmbeddingBridge(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([1,2],dtype=torch.long)
        self.gpu_indices=torch.tensor([1,2],dtype=torch.long)
        self.gpu_out=torch.ones(2,4)
        self.cpu_out=torch.ones(2,4)
        self.target=torch.device('cuda:0')
        self.calls=[]
    def fake_to(self,t,*a,**kw):
        self.calls.append((t,kw['device']))
        if t is self.x:return self.gpu_indices
        if t is self.gpu_out:return self.cpu_out
        raise AssertionError('Unexpected transfer')
    def test_cpu_indices_and_result_device(self):
        def original(x):
            self.assertIs(x,self.gpu_indices);return self.gpu_out
        with patch.object(torch.Tensor,'to',lambda t,*a,**kw:self.fake_to(t,*a,**kw)):
            self.assertIs(embedding_forward_bridge(original,self.target)(self.x),self.cpu_out)
        self.assertIs(self.calls[0][0],self.x)
        self.assertEqual(self.calls[0][1],self.target)
        self.assertIs(self.calls[1][0],self.gpu_out)
        self.assertEqual(self.calls[1][1],torch.device('cpu'))
    def test_keyword_input(self):
        def original(*,input):
            self.assertIs(input,self.gpu_indices);return self.gpu_out
        with patch.object(torch.Tensor,'to',lambda t,*a,**kw:self.fake_to(t,*a,**kw)):
            self.assertIs(embedding_forward_bridge(original,self.target)(input=self.x),self.cpu_out)
    def test_same_device_and_invalid_dtype_not_rewritten(self):
        with patch.object(torch.Tensor,'to',side_effect=AssertionError('unexpected transfer')):
            self.assertIs(embedding_forward_bridge(lambda x:x,torch.device('cpu'))(self.x),self.x)
            f=torch.ones(2)
            self.assertIs(embedding_forward_bridge(lambda x:x,self.target)(f),f)
    def test_install_restore_and_no_weight_move(self):
        m=torch.nn.Embedding(8,4)
        w=m.weight
        original=m.forward
        restore=install_embedding_bridge(m,torch.device('cpu'))
        self.assertTrue('forward' in m.__dict__)
        self.assertTrue(torch.equal(m(self.x),original(self.x)))
        restore();restore()
        self.assertFalse('forward' in m.__dict__)
        self.assertIs(m.weight,w)
    def test_existing_instance_forward_restored(self):
        m=torch.nn.Embedding(8,4)
        f=lambda x:x
        m.forward=f
        restore=install_embedding_bridge(m,torch.device('cpu'))
        restore()
        self.assertIs(m.forward,f)

if __name__=='__main__':unittest.main()
