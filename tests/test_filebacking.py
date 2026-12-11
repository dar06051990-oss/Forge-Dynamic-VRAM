import ast
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import torch
from safetensors.torch import save_file, load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import filebacking as f
from weights import layout

class TestFileBacking(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'sample.safetensors'
        self.expected=torch.arange(12,dtype=torch.float32).reshape(3,4)
        save_file({'weight':self.expected},str(self.path))
        self.owner=SimpleNamespace(handle=1,check=lambda:None)
        self.t=load_file(str(self.path))['weight']
        self.extent=f.parse_header(self.path)['weight']
        self.assertTrue(f.attach(self.t,self.owner,self.extent))
    def tearDown(self):
        del self.t
        self.tmp.cleanup()
    def test_exact_offset(self):
        off,n,dt,shape=self.extent
        with self.path.open('rb') as fp:
            fp.seek(off);raw=bytearray(fp.read(n))
        self.assertTrue(torch.equal(torch.frombuffer(raw,dtype=dt).reshape(shape),self.expected))
    def test_assign_keeps_provenance(self):
        with torch.inference_mode():
            model=torch.nn.Linear(4,3,bias=False,device='meta')
            model.load_state_dict({'weight':self.t},assign=True)
            self.assertIsNotNone(f.provenance(model.weight))
            self.assertEqual(model.weight.data_ptr(),self.t.data_ptr())
    def test_mutation_disables_disk_read(self):
        self.t.add_(1)
        self.assertIsNone(f.provenance(self.t))
    def test_clone_cast_and_slice_not_file_backed(self):
        for t in (self.t.clone(),self.t.to(torch.float16),self.t[1:],self.t.T):
            self.assertIsNone(f.provenance(t))
    def test_invalid_length(self):
        self.assertFalse(f.attach(self.t,self.owner,(0,1,torch.float32,(3,4))))
    def test_header_bounds(self):
        p=Path(self.tmp.name)/'bad.safetensors';p.write_bytes(b'\xff'*8)
        with self.assertRaises(ValueError):f.parse_header(p)
    def test_host_reader(self):
        calls=[]
        h=SimpleNamespace(read_file_slice=lambda *a,**k:calls.append((a,k)))
        self.assertTrue(f.copy_file(self.t,torch.empty_like(self.t),host=h,host_offset=512))
        self.assertEqual(calls, [((1,self.extent[0],self.extent[1]),{'offset':512})])
    def test_integer_and_fp8_file_provenance(self):
        path=Path(self.tmp.name)/'packed.safetensors'
        q=torch.arange(16,dtype=torch.int8);scale=torch.arange(4,dtype=torch.uint8)
        save_file({'weight':q,'scale':scale},str(path));header=f.parse_header(path)
        values=load_file(str(path));self.assertEqual(header['weight'][2],torch.int8)
        self.assertTrue(f.attach(values['weight'],self.owner,header['weight']))
        self.assertTrue(f.attach(values['scale'],self.owner,header['scale']))
        self.assertIsNotNone(f.provenance(values['weight']))
        reinterpret=values['scale'].view(torch.float8_e4m3fn)
        self.assertIsNone(f.provenance(reinterpret));info=f.packed_provenance(reinterpret)
        self.assertEqual(info.dtype,torch.float8_e4m3fn);self.assertEqual(info.offset,header['scale'][0])
        self.assertIsNone(f.packed_provenance(reinterpret[1:]));self.assertIsNone(f.packed_provenance(reinterpret.clone()))
        values['scale'].add_(1);self.assertIsNone(f.packed_provenance(reinterpret))
    def test_dual_file_destination(self):
        calls=[];host=SimpleNamespace(read_file_slice=lambda *a,**k:calls.append((a,k)))
        gpu=SimpleNamespace(dtype=self.t.dtype,shape=self.t.shape,device=torch.device('cuda:0'),is_contiguous=lambda:True,data_ptr=lambda:1234)
        self.assertTrue(f.copy_file(self.t,torch.empty_like(self.t),host=host,host_offset=512,stream=SimpleNamespace(cuda_stream=99),destination2=gpu))
        self.assertEqual(calls,[((1,self.extent[0],self.extent[1]),{'offset':512,'stream':99,'device_ptr':1234,'device':0})])
    def test_loader_inference_mode(self):
        old=f.Source;f.Source=lambda path:self.owner
        try:
            with torch.inference_mode():
                t=f.loader(load_file)(str(self.path))['weight']
                self.assertFalse(t.is_inference());self.assertIsNotNone(f.provenance(t))
        finally:f.Source=old

class TestPinCache(unittest.TestCase):
    def setUp(self):
        tree=ast.parse((ROOT/'pincache.py').read_text());nodes=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        self.available=10*1024**3
        class Host:
            def __init__(self,size,*a):self.raw=torch.empty(size,dtype=torch.uint8)
        self.now=100.0
        self.ns=dict(monotonic=lambda:self.now,OrderedDict=OrderedDict,torch=torch,psutil=SimpleNamespace(virtual_memory=lambda:SimpleNamespace(total=32*1024**3,available=self.available)),HostBuffer=Host,hostbuf_to_tensor=lambda h:h.raw,copy_file=lambda *a,**k:False,provenance=lambda p:True)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'pincache.py','exec'),self.ns)
        self.cache=self.ns['PinCache']()
        self.cache.limit=2048
        self.sources={'weight':torch.nn.Parameter(torch.ones(4,4),requires_grad=False)}
        self.geometry,self.size=layout(self.sources.items())
    def get(self,key,priority=1):
        return self.cache.get(key,self.geometry,self.size,self.sources,lambda s:tuple((k,weakref.ref(p),p._version) for k,p in s.items()),lambda a,s:all(r() is s[k] and r()._version==v for k,r,v in a),priority=priority)
    def test_active_auxiliary_survives_inactive_diffusion(self):
        self.cache.limit=2*self.size
        self.get(1)
        active=self.get(2,priority=0)
        self.cache.active_keys={2,3}
        self.assertIsNotNone(self.get(3))
        self.assertNotIn(1,self.cache.entries)
        self.assertIs(active,self.get(2,priority=0))

    def test_baseline_trace_reconciles_virtual_12_gib(self):
        import io,json
        gib=1024**3
        self.cache.limit=12*gib
        self.cache.bytes=12*gib
        self.cache.entries=OrderedDict((k,dict(size=gib,event=None,priority=1,model='Krea'))
                                       for k in range(12))
        self.ns['json']=json
        self.cache.trace_stream=io.StringIO()
        self.available=400*1024**2
        for _ in range(6):
            self.cache.trim(active=True)
        self.available=19762*1024**2
        self.now+=30
        self.cache.trim(active=True)
        events=[json.loads(line) for line in self.cache.trace_stream.getvalue().splitlines()]
        removed=[e for e in events if e['event']=='remove']
        self.assertEqual(sum(e['size'] for e in removed),12*gib)
        self.assertTrue(all(e['owner']=='Krea' and e['reason']=='pressure' for e in removed))
        self.assertEqual((events[-1]['cache'],events[-1]['limit']),(0,256*1024**2))

    def test_selective_retirement(self):
        a=self.get(1);b=self.get(2)
        self.cache.discard_keys([1,99])
        self.assertNotIn(1,self.cache.entries)
        self.assertIs(b,self.get(2))
        self.assertEqual(self.cache.bytes,self.size)

    def test_active_pressure_cap_recovery(self):
        self.get(1);self.available=0;self.cache.trim(active=True)
        self.assertEqual(self.cache.effective_limit(),0)
        self.now+=1
        self.available=7*1024**3;self.cache.trim(active=True)
        self.assertEqual(self.cache.effective_limit(),self.cache.limit)
        self.assertIsNotNone(self.get(2))

    def test_persistent_hit(self):
        x=self.get(1);self.assertIs(x,self.get(1));self.assertEqual(self.cache.hits,1)
    def test_pressure_evicts_after_event(self):
        x=self.get(1);calls=[];x['event']=SimpleNamespace(synchronize=lambda:calls.append(1));self.available=0;self.cache.trim();self.assertEqual(calls,[1]);self.assertEqual(self.cache.bytes,0)
    def test_mutation_invalidates(self):
        x=self.get(1);self.sources['weight'].add_(1);y=self.get(1);self.assertIsNot(x,y);self.assertEqual(self.cache.evictions,1)
    def test_bound_no_scan_churn(self):
        for i in range(4):self.assertIsNotNone(self.get(i))
        self.assertIsNone(self.get(5));self.assertEqual(self.cache.bytes,2048);self.assertEqual(self.cache.evictions,0)
    def test_warm_cache_not_evicted_during_layer_scan(self):
        x=self.get(1);self.available=512*1024**2
        self.assertIs(x,self.get(1));self.assertIsNone(self.get(2));self.assertEqual(self.cache.evictions,0)
        self.cache.trim();self.assertEqual(self.cache.bytes,0)
    def test_moderate_pressure_keeps_warm_cache(self):
        x=self.get(1);self.available=2*1024**3
        self.cache.trim();self.assertIs(x,self.get(1));self.assertEqual(self.cache.evictions,0)
    def test_auxiliary_ceiling(self):
        self.ns['AUX_LIMIT']=self.size
        self.assertIsNotNone(self.get(1,priority=0))
        self.assertIsNone(self.get(2,priority=0))
        self.assertIsNotNone(self.get(3))
        self.assertEqual(self.cache.aux_bytes,self.size)
        self.cache.clear();self.assertEqual(self.cache.aux_bytes,0)

    def test_diffusion_displaces_auxiliary_not_own_weights(self):
        self.cache.limit=2*self.size
        a=self.get(1);b=self.get(2,priority=0)
        self.assertIsNotNone(self.get(3))
        self.assertIs(a,self.get(1));self.assertNotIn(2,self.cache.entries)
        self.assertEqual(self.cache.aux_bytes,0)

    def test_phase_pressure_prefers_auxiliary_and_stops_at_target(self):
        self.get(1);self.get(2,priority=0)
        original=self.cache.remove;removed=[]
        self.available=2*1024**3
        def remove(k):
            removed.append(k);original(k);self.available=4*1024**3
        self.cache.remove=remove
        self.cache.trim(phase=True)
        self.assertEqual(removed,[2]);self.assertIn(1,self.cache.entries)
        self.assertEqual(self.cache.pressure_evictions,1)

    def test_periodic_active_pressure_reclaims_cache_hit(self):
        self.get(1);self.get(2,priority=0)
        self.ns['PRESSURE_INTERVAL']=4
        self.available=512*1024**2
        self.get(1) # tick 3; retain warm cache
        self.assertEqual(self.cache.evictions,0)
        self.assertIsNone(self.get(1)) # tick 4; pressure pass before lookup
        self.assertEqual(self.cache.active_pressure_checks,1)
        self.assertEqual(self.cache.pressure_evictions,2)
        self.assertEqual(self.cache.bytes,0)

    def test_pressure_pass_bounded_even_if_windows_counter_lags(self):
        # Fake large entry sizes; do not allocate GiB of test memory.
        mib=1024**2;size=1024*mib;self.cache.limit=12*size
        self.cache.entries=OrderedDict((i,{'size':size,'priority':0 if i==3 else 1,'event':None}) for i in range(5))
        self.cache.bytes=5*size;self.cache.aux_bytes=size
        self.available=1536*mib
        self.cache.trim(active=True) # one indivisible entry exceeds the pass budget
        self.assertNotIn(3,self.cache.entries)
        self.assertEqual(self.cache.pressure_evictions,1)
        self.cache.trim(active=True)
        self.assertEqual(self.cache.bytes,4*size)
        self.assertEqual(self.cache.effective_limit(),4*size)

    def test_pressure_cap_blocks_immediate_regrowth_and_recovers(self):
        self.get(1);self.available=0;self.cache.trim(active=True)
        self.assertEqual(self.cache.effective_limit(),0)
        self.available=5*1024**3
        self.assertIsNone(self.get(2))
        self.cache.trim(phase=True);self.assertEqual(self.cache.effective_limit(),0)
        self.now+=1
        self.available=5*1024**3
        self.cache.trim(phase=True);self.assertEqual(self.cache.effective_limit(),self.cache.limit)
        self.assertIsNotNone(self.get(2))

    def test_clear_resets_pressure_cap_for_next_model(self):
        self.get(1);self.available=0;self.cache.trim(active=True)
        self.cache.clear();self.available=8*1024**3
        self.assertIsNotNone(self.get(2))

    def test_dual_destination_populates_gpu_once(self):
        calls=[]
        def read(src,dest,**kw):
            calls.append(kw);dest.copy_(src);kw['destination2'].copy_(src);return True
        self.ns['copy_file']=read;gpu=torch.empty(self.size,dtype=torch.uint8)
        versions=lambda s:tuple((k,weakref.ref(p),p._version) for k,p in s.items())
        unchanged=lambda a,s:all(r() is s[k] and r()._version==v for k,r,v in a)
        x=self.cache.get(1,self.geometry,self.size,self.sources,versions,unchanged,gpu=gpu,stream=SimpleNamespace())
        self.assertTrue(x['uploaded']);self.assertEqual(len(calls),1)
        self.assertTrue(torch.equal(gpu[:64].view(torch.float32).reshape(4,4),self.sources['weight']))
        x=self.cache.get(1,self.geometry,self.size,self.sources,versions,unchanged,gpu=gpu,stream=SimpleNamespace())
        self.assertFalse(x['uploaded']);self.assertEqual(len(calls),1)
    def test_small_anonymous_scale_does_not_disable_pin(self):
        self.sources={'weight':torch.ones(64,dtype=torch.int8),'scale:scale':torch.ones(1)}
        self.geometry,self.size=layout(self.sources.items())
        self.ns['provenance']=lambda t:True if t is self.sources['weight'] else None
        self.assertIsNotNone(self.get(1))
    def test_no_anonymous_duplication(self):
        self.ns['provenance']=lambda p:None;self.assertIsNone(self.get(1));self.assertEqual(self.cache.bytes,0)

if __name__=='__main__':unittest.main()
