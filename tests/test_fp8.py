"""CPU/mock regression coverage for mixed FP8 eligibility and byte gathering."""
import ast
import sys
import types
import unittest
import weakref
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from quantized import eligible_layer, components, rebuild
from weights import aligned, layout, canonical_parameter
from test_packed import Q, Params

DTYPES=(torch.float16,torch.bfloat16,torch.float32)
FP8=(torch.float8_e4m3fn,torch.float8_e5m2)

def load_functions(names,ns):
    tree=ast.parse((ROOT/'runtime.py').read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'runtime.py','exec'),ns)

class FP8Eligibility(unittest.TestCase):
    def setUp(self):
        device=torch.device('cuda:0')
        self.ns=dict(torch=torch,DTYPES=DTYPES,FP8_DTYPES=FP8,RAW_FP8_READY=set(FP8),FP8_PACKED_FAILED=set(),
                     PACKED_READY=True,DEVICE=device,STATES=weakref.WeakKeyDictionary(),MANAGED_CLASSES=(torch.nn.Linear,torch.nn.RMSNorm,torch.nn.Embedding),
                     QuantizedTensor=Q,eligible_layer=eligible_layer,components=components,layout=layout,aligned=aligned,MIB=1024**2,
                     mm=types.SimpleNamespace(get_total_memory=lambda d:12*1024**3))
        load_functions({'plan','require_plan'},self.ns)
        self.patcher=types.SimpleNamespace(model=None,load_device=device,offload_device=torch.device('cpu'),
                     weight_wrapper_patches={},object_patches={},backup={},patches={},patches_uuid='mock')

    def plan(self,model):
        self.patcher.model=model
        return self.ns['plan'](self.patcher)

    def test_raw_fp8_and_bf16_group(self):
        for dt in FP8:
            with self.subTest(dtype=dt):
                layer=torch.nn.Linear(32,32,dtype=torch.bfloat16)
                layer.weight=torch.nn.Parameter(torch.ones(32,32).to(dt),requires_grad=False)
                spec,reason=self.plan(torch.nn.Sequential(layer))
                self.assertEqual(reason,'')
                self.assertEqual(spec, ([(layer,('weight','bias'))],1536,0))
                self.assertEqual(layer.weight.dtype,dt)

    def test_small_fp8_norm_is_paged_not_fixed(self):
        layer=torch.nn.RMSNorm(32,dtype=torch.float16)
        layer.weight=torch.nn.Parameter(torch.ones(32).to(FP8[0]),requires_grad=False)
        spec,reason=self.plan(torch.nn.Sequential(layer))
        self.assertEqual(reason,'');self.assertEqual(spec, ([(layer,('weight',))],512,0))

    def test_fp8_probe_failure_reports_path(self):
        layer=torch.nn.Linear(4,4,bias=False)
        layer.weight=torch.nn.Parameter(torch.ones(4,4).to(FP8[0]),requires_grad=False)
        self.ns['RAW_FP8_READY'].clear()
        spec,reason=self.plan(torch.nn.Sequential(layer))
        self.assertIsNone(spec);self.assertIn('0.weight',reason);self.assertIn('torch.float8_e4m3fn',reason);self.assertIn('probe did not pass',reason)

    def test_arbitrary_custom_fp8_not_silently_admitted(self):
        layer=torch.nn.Module();layer.weight=torch.nn.Parameter(torch.ones(4).to(FP8[0]),requires_grad=False)
        spec,reason=self.plan(torch.nn.Sequential(layer))
        self.assertIsNone(spec);self.assertIn('0.weight',reason);self.assertIn('Module/Parameter',reason)

    def test_integer_parameter_diagnostic(self):
        layer=torch.nn.Module();layer.foo=torch.nn.Parameter(torch.ones(4,dtype=torch.int64),requires_grad=False)
        self.patcher.model=torch.nn.Sequential(layer)
        with self.assertRaisesRegex(RuntimeError,r'0\.foo.*torch\.int64.*shape=\(4,\).*native fallback is prohibited'):
            self.ns['require_plan'](self.patcher)

    def test_raw_fp8_lora_remains_rejected(self):
        layer=torch.nn.Linear(32,32,bias=False);layer.weight=torch.nn.Parameter(torch.ones(32,32).to(FP8[0]),requires_grad=False)
        self.patcher.patches={'0.weight':[object()]}
        spec,reason=self.plan(torch.nn.Sequential(layer))
        self.assertIsNone(spec);self.assertIn('LoRA',reason)

    def test_raw_fp8_noncontiguous_rejected(self):
        layer=torch.nn.Linear(4,4,bias=False);layer.weight=torch.nn.Parameter(torch.ones(4,4).to(FP8[0]).t(),requires_grad=False)
        spec,reason=self.plan(torch.nn.Sequential(layer));self.assertIsNone(spec);self.assertIn('0.weight',reason)

class FP8Numerics(unittest.TestCase):
    def run_fetch(self,dt,packed=False):
        raw=torch.arange(16,dtype=torch.float32).reshape(4,4).to(dt)
        layer=torch.nn.Module()
        if packed:
            name='TensorCoreFP8E4M3Layout' if dt==FP8[0] else 'TensorCoreFP8E5M2Layout'
            layer.weight=Q(raw,name,Params(torch.tensor(.5),convrot=False))
            sources=components(layer.weight)
        else:
            with torch.inference_mode():
                layer.weight=canonical_parameter(torch.nn.Parameter(raw.clone(),requires_grad=False))
            sources={'weight':layer.weight}
        layer.bias=None
        geometry,size=layout(sources.items());buf=torch.zeros(size,dtype=torch.uint8)
        entry={'alloc':(None,0,size),'geometry':geometry,'quant':packed,'source':sources,'signature':None,'versions':{},'views':{},'original':layer.weight,'original_bias':None}
        state=types.SimpleNamespace(layers={layer:(False,entry)},hits=0,misses=0,fallback=0)
        sig=[1];ns=dict(torch=torch,DEVICE=torch.device('cpu'),weakref=weakref,QuantizedTensor=Q,rebuild=rebuild,
                        vbar_fault=lambda a:sig[0],vbar_signature_compare=lambda a,b:a==b,aimtorch=types.SimpleNamespace(aimdo_to_tensor=lambda a,d:buf))
        load_functions({'fetch_group','fetch_packed','fetch_components','group_sources'},ns)
        fetch=ns['fetch_packed' if packed else 'fetch_group']
        for mode in ('cold','warm','evict','fallback'):
            if mode=='evict':sig[0]=2;buf.zero_()
            if mode=='fallback':sig[0]=None
            w,b=fetch(state,layer,(torch.bfloat16,None),[])
            if packed:
                self.assertEqual(w._qdata.dtype,dt);self.assertTrue(torch.equal(w.dequantize(),raw.float()*.5))
            else:
                self.assertEqual(w.dtype,torch.bfloat16);self.assertTrue(torch.equal(w,raw.to(torch.bfloat16)))
                self.assertEqual(layer.weight.dtype,dt)
            self.assertIsNone(b)
        self.assertEqual((state.hits,state.misses,state.fallback),(1,2,1))

    def test_raw_fp8_numerics_and_reloads(self):
        for dt in FP8:
            with self.subTest(dtype=dt):self.run_fetch(dt)

    def test_packed_fp8_scale_and_reloads(self):
        for dt in FP8:
            with self.subTest(dtype=dt):self.run_fetch(dt,packed=True)

if __name__=='__main__':unittest.main()
