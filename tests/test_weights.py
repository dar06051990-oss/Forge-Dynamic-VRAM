import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import weakref
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from weights import canonical_parameter, layout

class TestWeights(unittest.TestCase):
    def test_resident_block_validates_source_geometry_versions_and_deferred_dtype(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/'runtime.py').read_text())
        func=next(n for n in tree.body if getattr(n,'name',None)=='resident_weights')
        ns={}
        exec(compile(ast.Module(body=[func],type_ignores=[]),'<resident>', 'exec'),ns)
        layer=torch.nn.Linear(4,4,bias=False)
        geometry,_=layout(layer.named_parameters())
        p=layer.weight
        view=p.detach().clone()
        entry=dict(geometry=geometry,versions={'weight':(weakref.ref(p),p._version)},views={'weight':view})
        def lookup():
            return ns['resident_weights'](entry,layer,(p.dtype,None))
        self.assertIs(lookup()[0],view)
        layer._forge_aimdo_logical_dtype={'weight':torch.float16}
        self.assertIsNone(lookup())
        layer._forge_aimdo_logical_dtype.clear()
        with torch.no_grad():
            p.add_(1)
            self.assertIsNone(lookup())
            entry['versions']['weight']=(weakref.ref(p),p._version)
            p.data=p.data.t()
            self.assertIsNone(lookup())
            layer.weight=torch.nn.Parameter(p.contiguous())
            self.assertIsNone(lookup())

    def test_inference_version(self):
        with torch.inference_mode():
            p=torch.nn.Parameter(torch.ones(8),requires_grad=False)
            self.assertTrue(p.is_inference())
            q=canonical_parameter(p)
            self.assertFalse(q.is_inference()); self.assertTrue(torch.equal(q,p))
            before=q._version;q.add_(1);self.assertGreater(q._version,before)
            self.assertIs(canonical_parameter(q),q)
    def test_group_layout(self):
        w=torch.ones(3,5,dtype=torch.bfloat16);b=torch.zeros(3,dtype=torch.float32)
        geometry,size=layout([('weight',w),('bias',b)])
        self.assertEqual(geometry['weight'][:2],(0,30));self.assertEqual(geometry['bias'][:2],(512,12));self.assertEqual(size,1024)
    def test_group_fetch_cache_and_mutation(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/'runtime.py').read_text())
        f=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('fetch_group','fetch_components','group_sources')]
        # CPU stand-in for the actual VBAR pointer and signature, no CUDA claims.
        layer=torch.nn.Linear(4,3,dtype=torch.bfloat16)
        geometry,size=layout(layer.named_parameters(recurse=False))
        raw=torch.zeros(size,dtype=torch.uint8)
        entry={'alloc':(None,0,size),'geometry':geometry,'signature':None,'versions':{},'views':{}}
        state=SimpleNamespace(layers={layer:(False,entry)},hits=0,misses=0,fallback=0)
        signature=[1]
        ns={'torch':torch,'DEVICE':torch.device('cpu'),'weakref':weakref,'vbar_fault':lambda a:signature[0],
            'vbar_signature_compare':lambda a,b:a==b,'PENDING':SimpleNamespace(items=False),
            'FILE_READS':0,'copy_file':lambda *a,**k:False,'provenance':lambda *a:None,'aimtorch':SimpleNamespace(aimdo_to_tensor=lambda a,d:raw)}
        exec(compile(ast.Module(body=f,type_ignores=[]),'<fetch>','exec'),ns)
        fetch=ns['fetch_group']
        with torch.inference_mode():
            w,b=fetch(state,layer,torch.bfloat16,[])
            self.assertTrue(torch.equal(w,layer.weight));self.assertTrue(torch.equal(b,layer.bias))
            fetch(state,layer,torch.bfloat16,[]);self.assertEqual((state.hits,state.misses),(1,1))
            layer.weight.add_(1);w,b=fetch(state,layer,torch.bfloat16,[])
            self.assertTrue(torch.equal(w,layer.weight));self.assertEqual(state.misses,2)
            signature[0]=2;raw.zero_();w,b=fetch(state,layer,torch.bfloat16,[])
            self.assertTrue(torch.equal(w,layer.weight));self.assertTrue(torch.equal(b,layer.bias));self.assertEqual(state.misses,3)
            signature[0]=None;w,b=fetch(state,layer,torch.bfloat16,[]);self.assertEqual(state.fallback,1);self.assertTrue(torch.equal(w,layer.weight))
            calls=[]
            entry['patches']={'weight':SimpleNamespace(prepare=lambda *args: calls.append('merge'))}
            ns.update(PIN_CACHE=None,apply_lora=lambda value,*args:value+2)
            expected=layer.weight+2
            signature[0]=3
            for _ in range(2):
                torch.testing.assert_close(fetch(state,layer,None,[])[0],expected)
            self.assertEqual(len(calls),1)
            layer.bias.add_(1)
            torch.testing.assert_close(fetch(state,layer,None,[])[0],expected)
            signature[0]=None
            torch.testing.assert_close(fetch(state,layer,None,[])[0],layer.weight)
            signature[0]=4
            raw.zero_()
            torch.testing.assert_close(fetch(state,layer,None,[])[0],expected)
            self.assertEqual(len(calls),3)

            # A BF16 source and an FP16 logical result share the same number
            # of VBAR bytes. Reinterpret the cached result only while valid.
            entry['compact_float']=True
            entry['patches']['weight'].values=[(1,SimpleNamespace(weights=(layer.weight,layer.bias)))]
            factor=[1.]
            ns.update(dense_patch_version=lambda _:factor[0],compact_linear_lora=lambda v,*a:v+factor[0])
            layer._forge_aimdo_logical_dtype={'weight':torch.float16}
            signature[0]=5
            for _ in range(2):
                result=fetch(state,layer,None,[])[0]
                torch.testing.assert_close(result,layer.weight.to(torch.float16)+1)
            self.assertEqual(len(calls),4)
            factor[0]=2.
            torch.testing.assert_close(fetch(state,layer,None,[])[0],layer.weight.to(torch.float16)+2)
            layer._forge_aimdo_logical_dtype.clear()
            torch.testing.assert_close(fetch(state,layer,None,[])[0],layer.weight+2)
            self.assertEqual(len(calls),6)

    def test_prefetch_promotes_when_vbar_available(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/'runtime.py').read_text())
        funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('fetch_group','fetch_components','group_sources')]
        layer=torch.nn.Linear(4,3,dtype=torch.float32)
        geometry,size=layout(layer.named_parameters(recurse=False))
        raw=torch.zeros(size,dtype=torch.uint8)
        entry={'alloc':(None,0,size),'geometry':geometry,'signature':None,'versions':{},'views':{}}
        state=SimpleNamespace(layers={layer:(False,entry)},hits=0,misses=0,fallback=0)
        calls=[]
        slot=SimpleNamespace(consume_parts=lambda *a:{'weight':layer.weight.clone(),'bias':layer.bias.clone()},finish=lambda:calls.append('finish'))
        ring=SimpleNamespace(discard=lambda k:None,find=lambda k,s:slot,promoted=0,cancel=lambda slot:calls.append('cancel'))
        def unexpected(*a,**kw):raise AssertionError('Prefetch must not read file a second time')
        ns=dict(torch=torch,DEVICE=torch.device('cpu'),weakref=weakref,FILE_READS=0,vbar_fault=lambda a:1,vbar_signature_compare=lambda a,b:a==b,copy_file=unexpected,aimtorch=SimpleNamespace(aimdo_to_tensor=lambda a,d:raw))
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'<fetch>','exec'),ns)
        with torch.no_grad():
            w,b=ns['fetch_group'](state,layer,torch.float32,[],ring)
            self.assertTrue(torch.equal(w,layer.weight));self.assertTrue(torch.equal(b,layer.bias))
            self.assertEqual(ring.promoted,1);self.assertEqual(calls,['finish'])
            ns['fetch_group'](state,layer,torch.float32,[],ring)
            self.assertEqual(calls,['finish','cancel']);self.assertEqual(state.hits,1)


class TestSDXLEmbeddings(unittest.TestCase):
    def test_float32_promotion_before_geometry_preserves_alias_and_values(self):
        from weights import prepare_clip_embeddings
        wrapper_type=type('CLIPEmbeddingForTextualInversion',(torch.nn.Module,),
                          {'__module__':'backend.text_processing.sd_engine'})
        block=torch.nn.Module()
        block.token_embedding=wrapper_type()
        block.token_embedding.wrapped=torch.nn.Embedding(128,64,dtype=torch.float16)
        block.token_embedding.weight=block.token_embedding.wrapped.weight
        block.position_embedding=torch.nn.Embedding(16,64,dtype=torch.float16)
        expected=block.token_embedding.weight.detach().float()
        with torch.inference_mode():
            extra,aliases=prepare_clip_embeddings(block)
            block.token_embedding.to(dtype=torch.float32)
            block.position_embedding.to(dtype=torch.float32)
            self.assertEqual(extra,2*(128+16)*64)
            self.assertIn(block.token_embedding,aliases)
            self.assertIs(block.token_embedding.weight,block.token_embedding.wrapped.weight)
            self.assertFalse(block.token_embedding.weight.is_inference())
            self.assertTrue(torch.equal(expected,block.token_embedding.weight))
            self.assertEqual(prepare_clip_embeddings(block)[0],0)

if __name__=='__main__': unittest.main()
