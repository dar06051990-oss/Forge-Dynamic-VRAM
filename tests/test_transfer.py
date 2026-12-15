import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace
import unittest
import weakref
import torch

ROOT=Path(__file__).resolve().parents[1]

class Event:
    def __init__(self,**kw):self.complete=False;self.waited=0
    def record(self,stream):pass
    def query(self):return self.complete
    def synchronize(self):self.complete=True;self.waited+=1

class Stream:
    def __init__(self,**kw):self.waits=[]
    def wait_event(self,e):self.waits.append(e)
    def synchronize(self):pass

class Host:
    def __init__(self,n,*a):self.raw=torch.empty(n,dtype=torch.uint8)
class GPU(Host):
    def get(self,n):return self.raw[:n]

class TestTransfer(unittest.TestCase):
    def setUp(self):
        tree=ast.parse((ROOT/'transfer.py').read_text())
        nodes=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        self.compute=Stream()
        cuda=SimpleNamespace(Stream=Stream,Event=Event,stream=lambda s:contextlib.nullcontext(),current_stream=lambda d:self.compute,current_device=lambda:0)
        t=SimpleNamespace(device=torch.device,cuda=cuda)
        self.ns=dict(copy_file=lambda *a,**k:False,torch=t,weakref=weakref,psutil=SimpleNamespace(virtual_memory=lambda:SimpleNamespace(available=8*1024**3)),HostBuffer=Host,VRAMBuffer=GPU,hostbuf_to_tensor=lambda h:h.raw,aimdo_to_tensor=lambda a,d:a)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'transfer.py','exec'),self.ns)
        self.ring=self.ns['TransferRing']('cuda:0')
        self.sources={'weight':torch.nn.Parameter(torch.ones(2,2)), 'bias':torch.nn.Parameter(torch.ones(2)*2)}
        self.geometry={'weight':(0,16,torch.float32,(2,2)), 'bias':(512,8,torch.float32,(2,))}
        self.size=1024
    def stage(self,key=1,speculative=False):return self.ring.stage(key,self.geometry,self.size,self.sources,speculative)
    def test_reserved_slots_survive_ram_pressure(self):
        self.assertEqual(self.ring.reserve(self.size),2)
        self.ns['psutil'].virtual_memory=lambda:SimpleNamespace(available=1)
        slot=self.stage();self.assertIsNotNone(slot)
        w,b=slot.consume(self.geometry,(None,None))
        self.assertTrue(torch.equal(w,self.sources['weight']))
        slot.finish();self.ring.close()
    def test_low_ram_reads_into_existing_host_buffer(self):
        self.ring.reserve(self.size)
        self.ns['psutil'].virtual_memory=lambda:SimpleNamespace(available=1)
        calls=[]
        def read(src,dest,**kw):
            calls.append(kw);dest.copy_(src);kw['destination2'].copy_(src);return True
        self.ns['copy_file']=read
        slot=self.stage();w,b=slot.consume(self.geometry,(None,None));slot.finish()
        self.assertEqual(len(calls),2);self.assertEqual(slot.file_reads,2)
        self.assertTrue(torch.equal(w,self.sources['weight']));self.assertTrue(torch.equal(b,self.sources['bias']))
        self.ring.close()
    def test_resident_fill_reads_cold_only(self):
        calls=[]
        def read(src,dest,**kw):
            calls.append(src);dest.copy_(src);return True
        self.ns['copy_file']=read
        views={n:torch.empty_like(t) for n,t in self.sources.items()}
        self.ring.copy_resident(1,self.geometry,self.sources,views,['weight','bias'],{'weight'})
        self.assertEqual(len(calls),1);self.assertIs(calls[0],self.sources['weight'])
        self.assertEqual(self.ring.resident_file_reads,1)
        self.assertTrue(all(torch.equal(t,views[n]) for n,t in self.sources.items()))
    def test_resident_fill_uses_pins_and_chains_event(self):
        raw=torch.zeros(self.size,dtype=torch.uint8)
        for n,(off,num,dt,shape) in self.geometry.items():raw[off:off+num].view(dt).view(shape).copy_(self.sources[n])
        old=Event();item={'raw':raw,'event':old,'uploaded':False}
        self.ring.cache=SimpleNamespace(lookup=lambda *a,**kw:item)
        views={n:torch.empty_like(t) for n,t in self.sources.items()}
        self.ring.copy_resident(1,self.geometry,self.sources,views,['weight','bias'],{'weight','bias'})
        self.assertEqual(self.compute.waits,[old]);self.assertIsNot(item['event'],old)
        self.assertEqual(self.ring.resident_cache_hits,1)
        self.assertTrue(all(torch.equal(t,views[n]) for n,t in self.sources.items()))
    def test_encoder_reuses_ring_without_growing_host_cache(self):
        self.ring.reuse_only=True
        self.ring.cache=SimpleNamespace(lookup=lambda *a,**kw:None)
        slot=self.stage()
        w,b=slot.consume(self.geometry,(None,None))
        self.assertTrue(torch.equal(w,self.sources['weight']))
        slot.finish()
        views={n:torch.empty_like(t) for n,t in self.sources.items()}
        self.ring.copy_resident(1,self.geometry,self.sources,views,list(views),set())
        self.assertTrue(torch.equal(views['weight'],self.sources['weight']))
        self.ring.close()

    def test_offline_fp8_slot_writeback_and_promotion(self):
        self.compute.record_event=Event
        dtype=torch.float8_e4m3fn
        self.geometry={'weight':(0,4,dtype,(2,2))}
        self.sources={'weight':torch.ones(2,2).to(dtype)}
        raw=torch.zeros(self.size,dtype=torch.uint8)
        raw[:4].view(dtype).copy_(self.sources['weight'].flatten())
        item=dict(raw=raw,event=None,registered=True,uploaded=False)
        self.ring.cache=SimpleNamespace(get=lambda *a,**kw:item,lookup=lambda *a,**kw:item)
        slot=self.stage()
        slot.consume_parts(self.geometry)
        patched=torch.full((2,2),1.5).to(dtype)
        item['versions']=self.ns['versions'](self.sources)
        self.ring.cache.modules={1:SimpleNamespace(_pins={'weights':item})}
        self.ring.remember_fp8(1,self.sources,'weight',self.geometry['weight'],patched)
        written=item['event']
        slot.finish()
        slot=self.stage()
        self.assertIn(written,self.ring.stream.waits)
        self.assertEqual(slot.fp8_merged,('weight',))
        self.assertTrue(torch.equal(slot.consume_parts(self.geometry)['weight'].float(),patched.float()))
        slot.finish()
        views={'weight':torch.empty_like(patched)}
        tags=self.ring.copy_resident(1,self.geometry,self.sources,views,['weight'],set())
        self.assertEqual(tags,('weight',))
        self.assertTrue(torch.equal(views['weight'].float(),patched.float()))
        self.assertTrue(torch.all(self.sources['weight'].float()==1))
        self.ring.close()

    def test_slot_waits_for_previous_vbar_host_read(self):
        raw=torch.zeros(self.size,dtype=torch.uint8)
        old=Event();item={'raw':raw,'event':old,'uploaded':False}
        self.ring.cache=SimpleNamespace(get=lambda *a,**kw:item)
        slot=self.stage();self.assertEqual(self.ring.stream.waits,[old]);self.assertIs(item['event'],slot.ready)
        self.ring.close()
    def test_auxiliary_priority_reaches_pin_cache(self):
        calls=[]
        self.ring.cache_priority=0
        self.ring.cache=SimpleNamespace(get=lambda *a,**kw:calls.append(kw['priority']))
        slot=self.stage();self.assertEqual(calls,[0]);self.assertIsNotNone(slot)
        slot.consume_parts(self.geometry);slot.finish();self.ring.close()

    def test_unregistered_hit_uses_existing_ring_and_waits_for_cpu_read(self):
        raw=torch.arange(self.size,dtype=torch.uint8)
        old=Event()
        item=dict(raw=raw,event=old,registered=False,uploaded=False)
        self.ring.cache=SimpleNamespace(get=lambda *args,**kwargs:item)
        slot=self.stage()
        self.assertEqual(old.waited,1)
        self.assertEqual(slot.bounced_bytes,self.size)
        self.assertTrue(torch.equal(slot.gpu_raw[:self.size],raw))
        self.ring.close()
    def test_numeric_gather_and_wait(self):
        s=self.stage();w,b=s.consume(self.geometry,(torch.float32,torch.float32));self.assertTrue(torch.equal(w,self.sources['weight']));self.assertTrue(torch.equal(b,self.sources['bias']));self.assertEqual(self.compute.waits,[s.ready]);s.finish();self.assertFalse(s.available());self.ring.close();self.assertIsNone(s.gpu)
    def test_packed_components_share_the_same_event(self):
        self.sources={'weight':torch.tensor([1,2,3],dtype=torch.int8),'scale:scale':torch.tensor([.5],dtype=torch.float32)}
        self.geometry={'weight':(0,3,torch.int8,(3,)),'scale:scale':(512,4,torch.float32,(1,))}
        slot=self.stage();parts=slot.consume_parts(self.geometry)
        self.assertTrue(torch.equal(parts['weight'],self.sources['weight']));self.assertTrue(torch.equal(parts['scale:scale'],self.sources['scale:scale']))
        self.assertEqual(self.compute.waits,[slot.ready]);slot.finish();self.ring.close()
    def test_wrong_prediction_not_consumed(self):
        s=self.stage(1,True);self.ring.discard(2);self.assertIsNone(self.ring.find(1,self.sources));self.assertFalse(s.available());self.assertIsNotNone(self.stage(2))
    def test_prefetch_survives_intervening_lookup(self):
        slot=self.stage(1,True)
        self.assertIsNone(self.ring.find(2,self.sources))
        self.assertIs(slot,self.ring.find(1,self.sources))
        slot.consume_parts(self.geometry)
        slot.finish()
        self.ring.close()
        self.assertEqual(self.ring.copies,1)
        self.assertEqual(self.ring.unused_bytes,0)

    def test_mutation_invalidates_ticket(self):
        s=self.stage(1,True)
        with torch.no_grad():self.sources['weight'].add_(1)
        self.assertIsNone(self.ring.find(1,self.sources));self.assertIsNone(s.ticket)
    def test_speculation_does_not_wait(self):
        for k in (1,2):
            s=self.stage(k);s.consume(self.geometry,(None,None));s.finish()
        self.assertIsNone(self.stage(3,True));self.assertIsNotNone(self.stage(3))
    def test_reuse_waits_for_compute(self):
        slots=[]
        for k in (1,2):
            s=self.stage(k);s.consume(self.geometry,(None,None));s.finish();slots.append((s,s.done))
        s=self.stage(3);old=next(e for sl,e in slots if sl is s);self.assertTrue(old.complete)
    def test_bounds_and_ram_guard(self):
        self.assertIsNone(self.ring.stage(1,self.geometry,self.ns['CAP']+1,self.sources));self.ns['psutil'].virtual_memory=lambda:SimpleNamespace(available=1);self.assertIsNone(self.stage())
    def test_phase_close_waits(self):
        s=self.stage(1,True);e=s.ready;self.ring.close();self.assertTrue(e.complete);self.assertIsNone(s.host)
    def test_prefetch_exact_match(self):
        s=self.stage(1,True);self.assertIs(s,self.ring.find(1,self.sources));self.assertEqual(self.ring.prefetches,1);self.assertEqual(self.ring.copies,1)

if __name__=='__main__':unittest.main()
