import ctypes
import sys
import unittest
import tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import filebacking as f
sys.modules['_forge_aimdo_filebacking']=f
from native_storage import native_view,assignment_bridge,compute_dtype,mark_dirty,bounce_dirty,vae_dtype_bridge

class FakeMapping:
    def __init__(self,path):
        self.buf=ctypes.create_string_buffer(path.read_bytes());self.bounces=0
    def get(self):return ctypes.addressof(self.buf)
    def bounce(self):self.bounces+=1;return True

class Owner:
    def __init__(self,path):self.mapping=FakeMapping(path)
    def check(self):pass

# Mirrors Forge's meta assign and eager target dtype conversion logic.
def forge_load(model,sd):
    is_meta=any(p.is_meta for p in model.parameters())
    if is_meta:
        for name,param in model.named_parameters():
            if name in sd and sd[name].dtype!=param.dtype:sd[name]=sd[name].to(param.dtype)
    return model.load_state_dict(sd,strict=False,assign=is_meta)

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'w.safetensors'
        self.expected=torch.arange(128*128,dtype=torch.float32).reshape(128,128)/128
        save_file({'weight':self.expected},str(self.path));self.owner=Owner(self.path)
        self.src=load_file(str(self.path))['weight'];self.extent=f.parse_header(self.path)['weight'];self.assertTrue(f.attach(self.src,self.owner,self.extent))
    def tearDown(self):
        del self.src
        self.temp.cleanup()
    def test_native_tensor_pointer(self):
        t=native_view(self.src);self.assertEqual(t.data_ptr(),self.owner.mapping.get()+self.extent[0]);self.assertTrue(torch.equal(t,self.expected));self.assertIsNotNone(f.provenance(t))
    def test_assign_and_deferred_cast(self):
        model=torch.nn.Linear(128,128,bias=False,dtype=torch.float16)
        with torch.inference_mode():assignment_bridge(forge_load,(torch.nn.Linear,))(model,{'weight':self.src})
        self.assertEqual(model.weight.dtype,torch.float32);self.assertEqual(model._forge_aimdo_logical_dtype['weight'],torch.float16)
        self.assertEqual(model.weight.data_ptr(),self.owner.mapping.get()+self.extent[0]);self.assertIsNotNone(f.provenance(model.weight))
        self.assertTrue(torch.equal(compute_dtype(model.weight,torch.float16,torch.float32),self.expected.half().float()))
    def test_mutated_source_not_reopened(self):
        self.src.add_(1);self.assertIsNone(native_view(self.src));model=torch.nn.Linear(128,128,bias=False,dtype=torch.float16);assignment_bridge(forge_load,(torch.nn.Linear,))(model,{'weight':self.src});self.assertTrue(torch.equal(model.weight,self.src.half()))
    def test_bounce_once(self):
        t=native_view(self.src);mark_dirty(t);mark_dirty(t);self.assertEqual(bounce_dirty(),1);self.assertEqual(self.owner.mapping.bounces,1);self.assertEqual(bounce_dirty(),0)
    def test_selective_bounce_preserves_active_mapping(self):
        a=native_view(self.src);other=Owner(self.path)
        src=load_file(str(self.path))['weight'];f.attach(src,other,self.extent)
        b=native_view(src);mark_dirty(a);mark_dirty(b)
        self.assertEqual(bounce_dirty({self.owner}),1)
        self.assertEqual(self.owner.mapping.bounces,1);self.assertEqual(other.mapping.bounces,0)
        self.assertEqual(bounce_dirty({other}),1);self.assertEqual(other.mapping.bounces,1)
        self.assertEqual(bounce_dirty(),0)
    def test_ineligible_untouched(self):
        model=torch.nn.Linear(128,128,bias=False,dtype=torch.float16);assignment_bridge(forge_load,())(model,{'weight':self.src});self.assertEqual(model.weight.dtype,torch.float16);self.assertFalse(hasattr(model,'_forge_aimdo_logical_dtype'))
    def test_vae_dtype_bridge_preserves_only_managed_mmap(self):
        layer=torch.nn.Linear(128,128,bias=False,dtype=torch.float32)
        assignment_bridge(forge_load,(torch.nn.Linear,))(layer,{'weight':self.src})
        model=torch.nn.Sequential(layer,torch.nn.Linear(2,2,dtype=torch.float32))
        ptr=layer.weight.data_ptr()
        class V:pass
        def init(self,model,dtype):model.to(dtype);self.model=model
        v=V();vae_dtype_bridge(init,(torch.nn.Linear,))(v,model,torch.float16)
        self.assertEqual(layer.weight.data_ptr(),ptr);self.assertEqual(layer.weight.dtype,torch.float32)
        self.assertEqual(layer._forge_aimdo_logical_dtype['weight'],torch.float16)
        self.assertEqual(model[1].weight.dtype,torch.float16);self.assertNotIn('to',model.__dict__)
    def test_vae_bridge_restores_on_exception(self):
        layer=torch.nn.Linear(128,128,bias=False,dtype=torch.float32)
        assignment_bridge(forge_load,(torch.nn.Linear,))(layer,{'weight':self.src})
        def fail(self,model):model.to(torch.float16);raise ValueError('test')
        with self.assertRaises(ValueError):vae_dtype_bridge(fail,(torch.nn.Linear,))(object(),layer)
        self.assertNotIn('to',layer.__dict__);self.assertIsNotNone(f.provenance(layer.weight))
    def test_quantized_load_preserves_caller_mode_and_hook_runs_outside(self):
        model=torch.nn.Linear(2,2);calls=[]
        def original(model,sd):calls.append(torch.is_inference_mode_enabled());return 5
        def hook(model):calls.append((model,torch.is_inference_mode_enabled()))
        with torch.inference_mode():result=assignment_bridge(original,(),hook)(model,{'a.comfy_quant':torch.zeros(1)})
        self.assertEqual(result,5);self.assertEqual(calls,[True,(model,False)])
    def test_quantized_mixed_model_inference_parameters_copy(self):
        # Regression: Qwen3.5 mixed model has ordinary inference parameters
        # as well as packed weights; Forge load_state_dict uses assign=False.
        with torch.inference_mode():
            model=torch.nn.Sequential(torch.nn.Embedding(8,4),torch.nn.Linear(4,4))
        sd={name:torch.full_like(p,2) for name,p in model.named_parameters()}
        sd['packed.comfy_quant']=torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError,'Inplace update to inference tensor'):
            with torch.inference_mode(False):forge_load(model,sd)
        for caller_mode in (True,False):
            seen=[]
            def hook(m):seen.append(torch.is_inference_mode_enabled())
            with torch.inference_mode(caller_mode):
                assignment_bridge(forge_load,(),hook)(model,sd)
                self.assertEqual(torch.is_inference_mode_enabled(),caller_mode)
            self.assertEqual(seen,[False])
            self.assertTrue(all(torch.equal(p,sd[name]) for name,p in model.named_parameters()))
    def test_quantized_normal_destination_no_forced_inference(self):
        model=torch.nn.Linear(2,2);seen=[]
        def original(m,sd):seen.append(torch.is_inference_mode_enabled());return forge_load(m,sd)
        sd={'weight':torch.ones(2,2),'bias':torch.zeros(2),'q.comfy_quant':torch.zeros(1)}
        assignment_bridge(original,())(model,sd)
        self.assertEqual(seen,[False]);self.assertTrue(torch.equal(model.weight,sd['weight']))
    def test_unmanaged_inference_buffers_copy(self):
        with torch.inference_mode():
            m=torch.nn.Module();m.register_buffer('b',torch.zeros(4))
        assignment_bridge(forge_load,())(m,{'b':torch.ones(4)})
        self.assertTrue(torch.equal(m.b,torch.ones(4)))
    def test_quantized_bypassed(self):
        model=torch.nn.Linear(128,128,bias=False,dtype=torch.float16);assignment_bridge(forge_load,(torch.nn.Linear,))(model,{'weight':self.src,'x.comfy_quant':torch.zeros(1)});self.assertFalse(hasattr(model,'_forge_aimdo_logical_dtype'))
if __name__=='__main__':unittest.main()
