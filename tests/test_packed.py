import ast
import dataclasses
from pathlib import Path
import sys
import types
import unittest
import weakref
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quantized import components, normalize, rebuild, eligible_layer
from weights import layout

ROOT=Path(__file__).resolve().parents[1]
@dataclasses.dataclass
class Params:
    scale: torch.Tensor
    orig_dtype: torch.dtype=torch.bfloat16
    orig_shape: tuple=(4,4)
    convrot: bool=True
    convrot_groupsize: int=256
class Q:
    def __init__(self,qdata,kind,params):
        self._qdata=qdata;self._layout_cls=kind;self._params=params
    @property
    def dtype(self):return self._params.orig_dtype
    def to(self,dtype=None):return Q(self._qdata,self._layout_cls,dataclasses.replace(self._params,orig_dtype=dtype))
    def dequantize(self):return self._qdata.float()*self._params.scale
    def __tensor_flatten__(self):
        self._param_scale=self._params.scale
        return ['_qdata','_param_scale'],(self._layout_cls,self._params)
    @staticmethod
    def __tensor_unflatten__(inner,ctx,outer_size,outer_stride):
        return Q(inner['_qdata'],ctx[0],dataclasses.replace(ctx[1],scale=inner['_param_scale']))

def functions(names,ns):
    tree=ast.parse((ROOT/'runtime.py').read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'runtime.py','exec'),ns)

class Packed(unittest.TestCase):
    def setUp(self):
        self.q=Q(torch.full((4,4),2,dtype=torch.int8),'TensorWiseINT8Layout',Params(torch.tensor(.5)))
        self.layer=types.SimpleNamespace(weight=self.q,bias=torch.ones(4))
        # hashable layer for state registry
        class L:pass
        layer=L();layer.weight=self.q;layer.bias=self.layer.bias;self.layer=layer
        source=components(self.q);source['bias']=self.layer.bias
        geo,size=layout(source.items());raw=torch.zeros(size,dtype=torch.uint8)
        self.entry={'quant':True,'source':source,'geometry':geo,'alloc':(None,0,size),'signature':None,'versions':{},'views':{},'original':self.q,'original_bias':self.layer.bias}
        self.state=types.SimpleNamespace(layers={layer:(False,self.entry)},hits=0,misses=0,fallback=0)
        self.sig=1;self.raw=raw
        ns=dict(torch=torch,weakref=weakref,DEVICE=torch.device('cpu'),rebuild=rebuild,QuantizedTensor=Q,vbar_fault=lambda a:self.sig,vbar_signature_compare=lambda a,b:a is not None and a==b,aimtorch=types.SimpleNamespace(aimdo_to_tensor=lambda a,d:raw))
        functions({'fetch_packed','fetch_components','group_sources'},ns);self.fetch=ns['fetch_packed']
    def get(self):return self.fetch(self.state,self.layer,(torch.bfloat16,torch.float32),[])
    def test_packed_geometry(self):
        self.assertEqual(self.entry['geometry']['weight'][1],16)
        self.assertEqual(self.entry['geometry']['scale:scale'][1],4)
    def test_reconstruct_and_cache_hit(self):
        w,b=self.get();self.assertEqual(w._qdata.dtype,torch.int8);self.assertEqual(w._params.convrot_groupsize,256);self.assertTrue(torch.equal(w.dequantize(),torch.ones(4,4)));self.assertTrue(torch.equal(b,self.layer.bias));self.get();self.assertEqual((self.state.hits,self.state.misses),(1,1))
    def test_scale_change_and_eviction(self):
        self.get();self.q._params.scale.fill_(2);w,_=self.get();self.assertTrue(torch.equal(w.dequantize(),torch.full((4,4),4.)));self.sig=2;self.raw.zero_();w,_=self.get();self.assertTrue(torch.equal(w.dequantize(),torch.full((4,4),4.)));self.assertEqual(self.state.misses,3)
    def test_fallback_keeps_layout(self):
        self.sig=None;w,_=self.get();self.assertEqual(w._layout_cls,self.q._layout_cls);self.assertEqual(self.state.fallback,1);self.assertTrue(torch.equal(w.dequantize(),torch.ones(4,4)))
    def test_offline_patch_reused_and_refilled_from_pristine_components(self):
        calls=[]
        patch_state=types.SimpleNamespace(valid=False)
        def apply(layer,base,destination):
            calls.append(destination is not None)
            if destination is None:
                return Q(base._qdata+1,base._layout_cls,base._params)
            destination._qdata.add_(1)
            patch_state.valid=True
            return destination
        patch_state.apply=apply
        self.entry['offline']=patch_state
        for _ in range(2):
            self.assertTrue((self.get()[0]._qdata==3).all())
        self.q._params.scale.mul_(2)
        self.assertTrue((self.get()[0]._qdata==3).all())
        self.sig=None
        self.assertTrue((self.get()[0]._qdata==3).all())
        self.sig=2
        self.raw.zero_()
        self.assertTrue((self.get()[0]._qdata==3).all())
        self.assertTrue((self.q._qdata==2).all())
        self.assertEqual(calls,[True,True,False,True])
    def test_packed_fallback_uses_shared_gather(self):
        self.sig=None
        copied={n:t.clone() for n,t in self.entry['source'].items()}
        calls=[]
        slot=types.SimpleNamespace(consume_parts=lambda geometry:copied)
        ring=types.SimpleNamespace(discard=lambda k:None,find=lambda k,s:slot,prefetch_hits=0)
        pinned=[];w,b=self.fetch(self.state,self.layer,(torch.bfloat16,torch.float32),pinned,ring)
        self.assertEqual(pinned,[slot]);self.assertEqual(ring.prefetch_hits,1)
        self.assertTrue(torch.equal(w.dequantize(),torch.ones(4,4)));self.assertTrue(torch.equal(b,self.layer.bias))
    def test_packed_promotion_copies_scales_too(self):
        copied={n:t.clone() for n,t in self.entry['source'].items()};calls=[]
        slot=types.SimpleNamespace(consume_parts=lambda geometry:copied,finish=lambda:calls.append('finish'))
        ring=types.SimpleNamespace(discard=lambda k:None,find=lambda k,s:slot,promoted=0,cancel=lambda slot:calls.append('cancel'))
        w,b=self.fetch(self.state,self.layer,(torch.bfloat16,torch.float32),[],ring)
        self.assertEqual(ring.promoted,1);self.assertEqual(calls,['finish']);self.assertTrue(torch.equal(w.dequantize(),torch.ones(4,4)))
        self.fetch(self.state,self.layer,(torch.bfloat16,torch.float32),[],ring)
        self.assertEqual(calls,['finish','cancel'])
    def test_replacement_rejected(self):
        self.layer.weight=Q(self.q._qdata.clone(),self.q._layout_cls,self.q._params)
        with self.assertRaisesRegex(RuntimeError,'replaced'):self.get()
    def test_unknown_layout_rejected(self):
        self.q._layout_cls='unknown'
        with self.assertRaises(ValueError):components(self.q)
    def test_inference_normalization(self):
        with torch.inference_mode():
            q=torch.ones(4,dtype=torch.int8);r=normalize(q)
        self.assertFalse(r.is_inference());self.assertEqual(q.data_ptr(),r.data_ptr())
    def test_factory_match(self):
        C=type('Linear',(),{'__module__':'backend.operations_mixed_precision','__qualname__':'mixed_precision_ops.<locals>.MixedPrecisionOps.Linear'})
        self.assertTrue(eligible_layer(C(),()));self.assertFalse(eligible_layer(torch.nn.Linear(2,2),()))
    def test_lora_private_copy(self):
        lora=types.ModuleType('backend.patcher.lora');lora.merge_lora_to_weight=lambda patches,w,key:w.add_(patches[0]);lora.string_to_seed=lambda key:7
        fl=types.ModuleType('backend.float');fl.stochastic_rounding=lambda w,dt,seed:w.to(dt)
        ns=dict(mm=types.SimpleNamespace(lora_compute_dtype=lambda device:torch.float32));functions({'apply_lora'},ns)
        w=torch.ones(2,2,dtype=torch.bfloat16)
        with patch.dict(sys.modules,{'backend.patcher.lora':lora,'backend.float':fl}):
            out=ns['apply_lora'](w,('x',(2,)),torch.bfloat16,torch.float16)
        self.assertTrue(torch.equal(w,torch.ones_like(w)));self.assertTrue(torch.equal(out,torch.full_like(out,3)));self.assertEqual(out.dtype,torch.float16)
class KitchenRoundTrip(unittest.TestCase):
    def test_packed_views_and_combined_convrot(self):
        import comfy_kitchen as ck
        from comfy_kitchen.tensor import QuantizedTensor, AsymW4A8Int8Layout
        from weights import aligned
        ns = dict(torch=torch, ck=ck, aligned=aligned)
        tree = ast.parse((ROOT / "combined.py").read_text())
        fn = next(n for n in tree.body if getattr(n, "name", "") == "cat_gathered")
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "combined.py", "exec"), ns)
        x = torch.randn(128, 256, generator=torch.Generator().manual_seed(7)).bfloat16()
        convrot = "AsymW4A8Int8Layout"
        packed = []
        for kind, bits in ((convrot, 4), (convrot, 6), ("TensorCoreMXFP8Layout", None),
                           ("TensorCoreNVFP4Layout", None), ("TensorCoreFP8Layout", None),
                           ("TensorWiseINT8Layout", None)):
            with self.subTest(layout=kind, bits=bits):
                q = QuantizedTensor.from_float(x, kind, **({"bits": bits} if bits else {}))
                source = components(q)
                geometry, size = layout(source.items())
                gathered = torch.empty(2 * size, dtype=torch.uint8)
                weights = []
                for start in (0, size):
                    parts = {}
                    for name, (offset, length, dtype, shape) in geometry.items():
                        view = gathered.narrow(0, start + offset, length).view(dtype).view(shape)
                        parts[name] = view.copy_(source[name])
                    weights.append(rebuild(q, parts, QuantizedTensor))
                expected = q.dequantize()
                self.assertTrue(torch.equal(weights[0].dequantize(), expected))
                if bits:
                    packed.append(q)
                    combined = ns["cat_gathered"](weights, gathered)
                    self.assertEqual(AsymW4A8Int8Layout.bits(combined), bits)
                    self.assertTrue(torch.equal(combined.dequantize(), torch.cat([expected, expected])))
        # Shared CK layout, incompatible physical row widths.
        self.assertIsNone(ns["cat_gathered"](packed, gathered))


if __name__=='__main__':unittest.main()
