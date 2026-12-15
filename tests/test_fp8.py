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
                     ops=None,is_bnb=lambda layer,ops:False,QuantizedTensor=Q,eligible_layer=eligible_layer,components=components,layout=layout,aligned=aligned,MIB=1024**2,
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

    def test_raw_fp8_lora_targets_keep_storage(self):
        for dtype in FP8:
            layer=torch.nn.Linear(32,32,bias=False)
            layer.weight=torch.nn.Parameter(torch.ones(32,32).to(dtype),requires_grad=False)
            self.patcher.patches={'0.weight':[object()]}
            spec,reason=self.plan(torch.nn.Sequential(layer))
            self.assertEqual(reason,'')
            self.assertEqual(spec[1],1024)
            self.assertEqual(layer.weight.dtype,dtype)
            self.ns['RAW_FP8_READY'].remove(dtype)
            self.assertIn('probe did not pass',self.plan(torch.nn.Sequential(layer))[1])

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

    def test_retire_obsolete_fp8_before_conditioning_only_at_top_level(self):
        retired=[]
        ns=dict(release=retired.append)
        load_functions({'prioritize_prompt_denoiser'},ns)
        model=object()
        patcher=types.SimpleNamespace(model=model,patches_uuid='new')
        state=types.SimpleNamespace(uuid='previous',raw_fp8=2,vbar=None,patch_count=1)
        manager=types.SimpleNamespace(denoisers=[lambda:patcher],frames=[set(),set()])
        def enter():
            ns['prioritize_prompt_denoiser'](manager,{model:state})
        enter()
        manager.frames.pop()
        state.patch_count=0
        enter()
        state.patch_count=1
        state.uuid='new'
        enter()
        self.assertFalse(retired)
        state.uuid='previous'
        enter()
        self.assertEqual(retired,[model])

    def test_online_fp8_live_strength_keeps_source_immutable(self):
        ns=dict(torch=torch,DTYPES=DTYPES)
        load_functions({'online_fp8'},ns)
        for dtype in FP8:
            base=torch.ones(8,8).to(dtype)
            for compute in (torch.float16,torch.bfloat16):
                def patch(value):
                    self.assertEqual(value.dtype,compute)
                    return value.add_(strength)
                for strength in (0.5,0.25,0.,0.5):
                    result=ns['online_fp8'](base,[patch],compute)
                    self.assertTrue(torch.all(result==1+strength))
                    self.assertTrue(torch.all(base.float()==1))
            with self.assertRaises(RuntimeError):
                ns['online_fp8'](base,[patch],dtype)

    def test_patched_host_reload_skips_double_merge(self):
        for dtype in FP8:
            layer=torch.nn.Linear(4,4,bias=False)
            layer.weight=torch.nn.Parameter(torch.ones(4,4).to(dtype),requires_grad=False)
            geometry,size=layout([('weight',layer.weight)])
            buf=torch.zeros(size,dtype=torch.uint8)
            def unexpected(*args):
                self.fail('double merge of a prepared FP8 page')
            entry=dict(alloc=(None,0,size),geometry=geometry,signature=None,versions={},views={},
                       patches={'weight':types.SimpleNamespace(prepare=unexpected)},fp8_offline=('weight',))
            state=types.SimpleNamespace(layers={layer:(False,entry)},hits=0,misses=0,fallback=0)
            def refill(key,geometry,sources,views,stale,cold):
                views['weight'].copy_(torch.full((4,4),1.5).to(dtype))
                return ('weight',)
            ring=types.SimpleNamespace(find=lambda *_:None,copy_resident=refill)
            ns=dict(torch=torch,weakref=weakref,DEVICE=torch.device('cpu'),PIN_CACHE=None,
                    vbar_fault=lambda _:1,vbar_signature_compare=lambda a,b:a==b,
                    aimtorch=types.SimpleNamespace(aimdo_to_tensor=lambda *_:buf))
            load_functions({'fetch_group','fetch_components','group_sources'},ns)
            for _ in range(2):
                result,_=ns['fetch_group'](state,layer,torch.bfloat16,[],ring)
                self.assertTrue(torch.all(result==1.5))

    def test_offline_fp8_cache_and_eviction(self):
        for dtype in FP8:
            layer=torch.nn.Linear(4,4,bias=False)
            layer.weight=torch.nn.Parameter(torch.ones(4,4).to(dtype),requires_grad=False)
            geometry,size=layout([('weight',layer.weight)])
            buf=torch.zeros(size,dtype=torch.uint8)
            patch=types.SimpleNamespace(prepare=lambda *_:0.5)
            entry=dict(alloc=(None,0,size),geometry=geometry,signature=None,versions={},views={},
                       patches={'weight':patch},fp8_offline=('weight',))
            state=types.SimpleNamespace(layers={layer:(False,entry)},hits=0,misses=0,fallback=0)
            calls=[]
            def merge(base,strength,stored,requested):
                calls.append(stored)
                return (base.float()+strength).to(stored)
            sig=[1]
            ns=dict(torch=torch,weakref=weakref,DEVICE=torch.device('cpu'),PIN_CACHE=None,
                    vbar_fault=lambda _:sig[0],vbar_signature_compare=lambda a,b:a==b,
                    apply_lora=merge,aimtorch=types.SimpleNamespace(aimdo_to_tensor=lambda *_:buf))
            load_functions({'fetch_group','fetch_components','group_sources'},ns)
            for generation in (1,1,2,2,None,3):
                sig[0]=generation
                w,_=ns['fetch_group'](state,layer,torch.bfloat16,[])
                self.assertTrue(torch.all(w==1.5))
                self.assertTrue(torch.all(layer.weight.float()==1))
            self.assertEqual(calls,[dtype]*4)
            with torch.no_grad():
                layer.weight.copy_(torch.full((4,4),2.).to(dtype))
            w,_=ns['fetch_group'](state,layer,torch.bfloat16,[])
            self.assertTrue(torch.all(w==2.5))
            self.assertEqual(len(calls),5)

    def test_raw_fp8_numerics_and_reloads(self):
        for dt in FP8:
            with self.subTest(dtype=dt):self.run_fetch(dt)

    def test_packed_fp8_scale_and_reloads(self):
        for dt in FP8:
            with self.subTest(dtype=dt):self.run_fetch(dt,packed=True)

if __name__=='__main__':unittest.main()
