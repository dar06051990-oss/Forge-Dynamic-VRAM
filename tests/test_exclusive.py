import ast
import contextlib
from pathlib import Path
import unittest
import weakref
from types import SimpleNamespace
import tempfile
from unittest.mock import patch
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from weights import canonical_parameter

ROOT=Path(__file__).resolve().parents[1]

def functions(filename,names,ns):
    tree=ast.parse((ROOT/filename).read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),filename,'exec'),ns)


class TestExclusive(unittest.TestCase):
    def test_encoder_keeps_only_the_matching_prompt_denoiser(self):
        ns={}
        functions('runtime.py',{'prioritize_prompt_denoiser'},ns)
        patcher=self.Patcher('diffusion')
        patcher.patches_uuid=1
        pages=[4096]
        state=SimpleNamespace(uuid=1,vbar=SimpleNamespace(loaded_size=lambda:pages[0],
                                                        prioritize=lambda:self.calls.append('priority')))
        select=ns['prioritize_prompt_denoiser']
        manager=SimpleNamespace(denoisers=[lambda:patcher])
        states={patcher.model:state}
        select(manager,states)
        patcher.patches_uuid=2
        select(manager,states)
        state.uuid=2
        pages[0]=0
        select(manager,states)
        manager.denoisers.clear()
        select(manager,states)
        self.assertEqual(self.calls,['priority'])

    def test_zero_copy_cpu_mmap(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'weights.bin'
            path.write_bytes(b'\x00'*4096)
            with torch.inference_mode():
                original=torch.nn.Parameter(torch.from_file(str(path),shared=False,size=1024,dtype=torch.float32),requires_grad=False)
                normalized=canonical_parameter(original)
                self.assertEqual(original.data_ptr(),normalized.data_ptr())
                self.assertFalse(normalized.is_inference())
                self.assertEqual(original.untyped_storage().data_ptr(),normalized.untyped_storage().data_ptr())
                del original
                self.assertEqual(float(normalized.sum()),0.)
                del normalized

    def setUp(self):
        self.calls=[]
        class Root(torch.nn.Module): pass
        class Patcher:
            def __init__(self,name,root_type=Root):
                self.model=root_type()
                self.model.name=name
                self.offload_device=torch.device('cpu')
            def model_patches_models(self):return []
            def loaded_size(self):return 0
        class Loaded:
            def __init__(self,m):self.model=m
        def fail(*a,**k):raise AssertionError('Native policy was called')
        class Vbar:
            def __init__(self,name,calls):self.name=name;self.calls=calls
            def deprioritize(self):self.calls.append(('deprioritize',self.name))
        states=weakref.WeakKeyDictionary()
        def prepare(m,spec):
            self.calls.append(('prepare',m.model.name))
            if m.model not in states:
                states[m.model]=SimpleNamespace(name=m.model.name,vbar=Vbar(m.model.name,self.calls),loaded=lambda:0,previous=None,streamed=set())
        def plan(m):return (None,'quantized') if m.model.name=='bad' else (('spec',), '')
        mm=SimpleNamespace(LoadedModel=Loaded,current_loaded_models=[],load_models_gpu=fail,free_memory=fail,set_reserved_memory=fail)
        ops=SimpleNamespace(ForgeOperations=SimpleNamespace(Linear=object),weights_manual_cast=fail,main_stream_worker=fail,stream=SimpleNamespace(should_use_stream=lambda:True))
        ns=dict(DIRTY=set(),MIB=1024**2,PIN_CACHE=None,torch=torch,weakref=weakref,contextlib=contextlib,mm=mm,ops=ops,ModelPatcher=Patcher,STATES=states,ACTIVE_ROOTS=weakref.WeakSet(),INSTALLED=False,MANAGED_CLASSES=(),DEVICE=None,plan=plan,prepare=prepare,report=lambda st:None,PENDING=SimpleNamespace(drain=lambda:None),close_transfer=lambda:None,bounce_dirty=lambda:0)
        functions('runtime.py',{'install','require_plan'},ns)
        ns['install'](torch.device('cuda:0'))
        self.mm=mm;self.Patcher=Patcher;self.states=states;self.ops=ops;self.ns=ns

    @patch("psutil.virtual_memory", return_value=SimpleNamespace(available=8*1024**3))
    def test_three_phases_no_native_manager(self, _memory):
        clip,diff,vae=[self.Patcher(n) for n in ('clip','diffusion','vae')]
        for p in (clip,diff,vae,diff):self.mm.load_models_gpu([p],memory_required=1000000)
        self.assertEqual(len(self.states),3)
        self.assertEqual(self.calls,[('prepare','clip'),('prepare','diffusion'),('prepare','vae'),('prepare','diffusion')])
        self.assertEqual(sum(r.currently_used for r in self.mm.current_loaded_models),1)

    @patch('psutil.virtual_memory',return_value=SimpleNamespace(available=8*1024**3))
    def test_repeat_sampling_does_not_demote_resident_models(self,_memory):
        enc=self.Patcher('clip',type('JointTextEncoder',(torch.nn.Module,),{}))
        diff=self.Patcher('diff',type('KModel',(torch.nn.Module,),{}))
        vae=self.Patcher('vae',type('AutoencoderKLFlux2',(torch.nn.Module,),{}))
        for p in (enc,diff,vae,diff,vae,diff,vae):
            self.mm.load_models_gpu([p])
        self.assertEqual(self.calls,[('prepare',p.model.name) for p in (enc,diff,vae,diff,vae,diff,vae)])
        self.assertEqual(len(self.states),3)
        self.assertEqual([r.model for r in self.mm.current_loaded_models if r.currently_used],[vae])

    @patch('psutil.virtual_memory',return_value=SimpleNamespace(available=8*1024**3))
    def test_learned_misses_survive_phase_handoff(self,_memory):
        diff,vae=self.Patcher('diffusion'),self.Patcher('vae')
        self.mm.load_models_gpu([diff]);self.states[diff.model].streamed.add('learned')
        self.mm.load_models_gpu([vae]);self.mm.load_models_gpu([diff])
        self.assertIn('learned',self.states[diff.model].streamed)

    @patch('psutil.virtual_memory',return_value=SimpleNamespace(available=8*1024**3))
    def test_reference_companions_retained_until_diffusion(self,_memory):
        enc=self.Patcher('clip',type('JointTextEncoder',(torch.nn.Module,),{}))
        vae=self.Patcher('vae',type('Wan22VAE',(torch.nn.Module,),{}))
        diff=self.Patcher('diff',type('KModel',(torch.nn.Module,),{}))
        for p in (enc,vae,enc,vae):self.mm.load_models_gpu([p])
        self.assertFalse(any(c[0]=='deprioritize' for c in self.calls))
        self.assertEqual(sum(r.currently_used for r in self.mm.current_loaded_models),2)
        self.mm.load_models_gpu([diff])
        self.assertFalse(any(c[0]=='deprioritize' for c in self.calls))
        self.assertEqual(sum(r.currently_used for r in self.mm.current_loaded_models),1)

    @patch('psutil.virtual_memory',return_value=SimpleNamespace(available=8*1024**3))
    def test_replacing_same_role_does_not_keep_old_encoder(self,_memory):
        cls=type('JointTextEncoder',(torch.nn.Module,),{})
        enc,other=self.Patcher('clip',cls),self.Patcher('new',cls)
        vae=self.Patcher('vae',type('Wan22VAE',(torch.nn.Module,),{}))
        for p in (enc,vae,other):self.mm.load_models_gpu([p])
        self.assertFalse(any(c[0]=='deprioritize' for c in self.calls))
        self.assertFalse(any(r.currently_used for r in self.mm.current_loaded_models if r.model is enc))
        self.assertEqual(sum(r.currently_used for r in self.mm.current_loaded_models),2)

    def test_mmap_cleanup_uses_shared_headroom_and_preserves_incoming(self):
        from unittest.mock import Mock
        gib=1024**3
        diff,vae=self.Patcher('diffusion'),self.Patcher('vae')
        with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=8*gib)):
            self.mm.load_models_gpu([diff])
            self.mm.load_models_gpu([vae])
        old_owner,shared_owner,active_owner=object(),object(),object()
        self.states[diff.model].file_owners={old_owner,shared_owner}
        self.states[vae.model].file_owners={shared_owner,active_owner}
        self.ns['DIRTY'].update({old_owner,shared_owner,active_owner})
        manager=SimpleNamespace(headroom=3*gib,activate=Mock(),boundary_pressure=Mock())
        self.ns['PIN_CACHE']=manager
        # Avoid transfer-ring allocation in these mock models.
        for state in self.states.values():
            state.staged=0
            state.layers={}
        self.mm.total_vram=12282
        bounce=Mock(return_value=1)
        self.ns['bounce_dirty']=bounce
        with patch('torch.cuda.synchronize') as sync:
            # Previously this would bounce at every handoff below 6 GiB.
            with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=5*gib)):
                self.mm.load_models_gpu([vae])
            bounce.assert_not_called()
            sync.assert_not_called()
            # Below actual headroom, release only the inactive dirty mapping.
            with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=2*gib)):
                self.mm.load_models_gpu([vae])
            bounce.assert_called_once_with({old_owner})
            sync.assert_called_once_with(torch.device('cuda:0'))

    def test_preflight_failure_no_partial_load(self):
        good,bad=self.Patcher('clip'),self.Patcher('bad')
        with self.assertRaisesRegex(RuntimeError,'native fallback is prohibited'):
            self.mm.load_models_gpu([good,bad])
        self.assertEqual(self.calls,[])
        self.assertEqual(len(self.states),0)

    def test_forced_load_refused(self):
        p=self.Patcher('clip')
        with self.assertRaisesRegex(RuntimeError,'Forced full load'):
            self.mm.load_models_gpu([p],force_full_load=True)
        self.assertEqual(self.calls,[])

    def test_native_controls_are_inert(self):
        self.assertEqual(self.mm.set_reserved_memory(0.5),0)
        self.assertEqual(self.mm.extra_reserved_memory(),0)
        self.assertEqual(self.mm.minimum_inference_memory(),0)
        self.assertEqual(self.mm.NUM_STREAMS,0)
        self.assertFalse(self.ops.stream.should_use_stream())
        self.assertEqual(self.mm.text_encoder_initial_device(None,None),torch.device('cpu'))
        self.assertEqual(self.mm.unet_initial_load_device(1,torch.float16),torch.device('cpu'))
        self.assertEqual(self.mm.vae_offload_device(),torch.device('cpu'))

if __name__=='__main__':unittest.main()
