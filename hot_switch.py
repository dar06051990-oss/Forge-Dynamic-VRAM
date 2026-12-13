"""Experimental, guarded mode handoff. Never deinitialize AIMDO inside Forge."""
import functools
import gc
import importlib
import sys
import threading
import types
import weakref

PREFIX = '[Forge Dynamic VRAM] '


def forge_modules():
    return [m for name,m in tuple(sys.modules.items())
            if isinstance(m,types.ModuleType) and
            (name in ('backend','modules','modules_forge') or
             name.startswith(('backend.','modules.','modules_forge.')))]


def rebind_aliases(pairs, modules=None):
    """Update direct imports of exact functions, not unrelated wrappers."""
    by_id={id(a):(a,b) for a,b in pairs if callable(a) and callable(b) and a is not b}
    for mod in forge_modules() if modules is None else modules:
        for name,value in tuple(vars(mod).items()):
            pair=by_id.get(id(value))
            if pair is not None and value is pair[0]:
                setattr(mod,name,pair[1])


class PatchSet:
    def __init__(self, targets):
        self.items=[]
        seen=set()
        for owner,names in targets:
            for name in names:
                if hasattr(owner,name) and (id(owner),name) not in seen:
                    seen.add((id(owner),name))
                    self.items.append((owner,name,getattr(owner,name)))
        self.changes=[]
        self.pairs=[]

    def seal(self):
        # Several manager functions are replaced by the same runtime function.
        # Give each original callable its own dispatch identity for restoration.
        wrappers={}
        for owner,name,old in self.items:
            new=getattr(owner,name)
            if new is old:
                continue
            if isinstance(owner,types.ModuleType) and callable(old) and callable(new):
                key=(id(old),id(new))
                if key not in wrappers:
                    @functools.wraps(new)
                    def dispatch(*args,_fn=new,**kwargs):
                        return _fn(*args,**kwargs)
                    wrappers[key]=dispatch
                    self.pairs.append((old,dispatch))
                new=wrappers[key]
                setattr(owner,name,new)
            self.changes.append((owner,name,old,new))
        rebind_aliases(self.pairs)

    def verify(self):
        for owner,name,old,new in self.changes:
            if getattr(owner,name) is not new:
                raise RuntimeError(PREFIX+'A third-party hook changed '+name+'; restart required for a safe switch.')

    def restore(self):
        self.verify()
        for owner,name,old,new in reversed(self.changes):
            setattr(owner,name,old)
        rebind_aliases([(new,old) for old,new in self.pairs])

    def restore_partial(self):
        # Best effort only; caller blocks generation after a failed mutation.
        for owner,name,old in reversed(self.items):
            setattr(owner,name,old)
        rebind_aliases([(new,old) for old,new in self.pairs])


def capture_targets(runtime):
    from backend import utils, state_dict
    from backend.args import args
    from backend.patcher.vae import VAE
    from backend.text_processing._comfy import SDClipModel
    mm,ops=runtime.mm,runtime.ops
    sampler=importlib.import_module('backend.sampling.sampling_function')
    targets=[
        (mm,('load_models_gpu','free_memory','unload_model','set_reserved_memory',
             'extra_reserved_memory','minimum_inference_memory','unet_initial_load_device',
             'text_encoder_initial_device','text_encoder_device','vae_device','unet_offload_device',
             'text_encoder_offload_device','vae_offload_device','NUM_STREAMS','pin_memory',
             'unpin_memory','use_more_memory')),
        (mm.LoadedModel,('model_memory_required','model_load','model_unload')),
        (runtime.ModelPatcher,('patch_weight_to_device','load','patch_model','partially_load',
                              'unpatch_model','detach','partially_unload','loaded_size')),
        (ops,('weights_manual_cast','main_stream_worker')),
        (ops.stream,('should_use_stream',)),
        (utils,('load_torch_file','MMAP_TORCH_FILES')),
        (state_dict,('load_state_dict',)),
        (VAE,('__init__',)),
        (SDClipModel,('process_tokens',)),
        (sampler,('memory_management',)),
        (args,('mmap_torch_files',)),
    ]
    for name in ('backend.operations_mixed_precision','backend.nn.anima'):
        mod=sys.modules.get(name)
        if mod is not None:
            targets.append((mod,('weights_manual_cast','main_stream_worker')))
    mod=sys.modules.get('backend.loader')
    if mod is not None:
        targets.append((mod,('load_torch_file','load_state_dict')))
    return PatchSet(targets),SDClipModel,utils,args


class HotSwitch:
    def __init__(self,runtime,device):
        self.runtime=runtime
        self.device=device
        self.active=False
        self.patches=None
        self.fatal=False
        self.lock=threading.RLock()
        self.depth=0

    def old_roots(self):
        from modules import sd_models
        roots={}
        def add(value):
            if value is not None:
                try: roots[id(value)]=weakref.ref(value)
                except TypeError: pass
        for root in self.runtime.STATES:
            add(root)
        for record in self.runtime.mm.current_loaded_models:
            patcher=getattr(record,'model',None)
            add(getattr(patcher,'model',None))
        model=sd_models.model_data.sd_model
        for key in ('forge_objects','forge_objects_original','forge_objects_after_applying_lora'):
            objects=getattr(model,key,None)
            for name in ('unet','clip','vae'):
                obj=getattr(objects,name,None)
                patcher=getattr(obj,'patcher',obj)
                add(getattr(patcher,'model',None))
        return list(roots.values())

    def unload(self,p):
        from modules import sd_models
        r=self.runtime
        if r.PIN_CACHE is not None and r.PIN_CACHE.frames:
            raise RuntimeError(PREFIX+'Cannot switch while AIMDO generation is active.')
        clear=getattr(p,'clear_prompt_cache',None)
        if callable(clear):
            clear()
        refs=self.old_roots()
        r.torch.cuda.synchronize(self.device)
        sd_models.unload_model_weights()
        r.torch.cuda.synchronize(self.device)
        gc.collect()
        r.mm.soft_empty_cache()
        if r.mm.current_loaded_models or r.STATES or r.LAYERS or r.TRANSFER is not None:
            raise RuntimeError(PREFIX+'Previous manager still owns model weights; restart required.')
        if r.PIN_CACHE is not None and (r.PIN_CACHE.bytes or r.PIN_CACHE.TOTAL_PINNED_MEMORY):
            raise RuntimeError(PREFIX+'Pinned weight buffers still active; restart required.')
        if any(ref() is not None for ref in refs):
            raise RuntimeError(PREFIX+'An extension still references the previous model; release it or restart before switching.')
        # Do not let native Forge write to a retained read-only ModelMMAP view.
        if self.active and r.DIRTY:
            raise RuntimeError(PREFIX+'Mapped weight owners still referenced; restart required.')

    def switch(self,enable,p):
        if self.fatal:
            raise RuntimeError(PREFIX+'Previous handoff failed; restart Forge.')
        if enable==self.active:
            return
        r=self.runtime
        if not enable:
            self.patches.verify()
        # No global hooks are changed until the prior manager is drained.
        self.unload(p)
        if enable:
            patches,clip,utils,args=capture_targets(r)
            try:
                args.mmap_torch_files=True
                utils.MMAP_TORCH_FILES=True
                r.install(self.device,clip_class=clip)
                r.install_file_backing()
                r.install_sampler()
                patches.seal()
            except BaseException:
                self.fatal=True
                patches.restore_partial()
                raise
            self.patches=patches
            self.active=True
        else:
            try:
                self.patches.restore()
                r.INSTALLED=False
                r.PIN_CACHE=None
                self.patches=None
                self.active=False
                from modules import shared
                r.mm.set_reserved_memory(float(shared.opts.setting_allocated_vram))
            except BaseException:
                self.fatal=True
                raise
        print(PREFIX+('AIMDO enabled' if self.active else 'Forge native manager enabled'))

    def generation(self,original,p,*args,**kwargs):
        from modules import shared
        boot=sys.modules['_forge_aimdo_bootstrap']
        with self.lock:
            if self.depth==0:
                if self.fatal:
                    raise RuntimeError(PREFIX+'Restart Forge after a failed manager handoff.')
                wanted=bool(getattr(shared.opts,boot.OPTION,False))
                if wanted!=self.active:
                    if getattr(p,'txt2img_upscale',False):
                        raise RuntimeError(PREFIX+'Use normal Generate once after switching managers, then Hires upscale.')
                    self.switch(wanted,p)
                boot.active=self.active
                boot.status='ENABLED — AIMDO' if self.active else 'OFF — Forge native memory manager (fast switch ready)'
            self.depth+=1
            try:
                return original(p,*args,**kwargs)
            finally:
                self.depth-=1

    def wrap_generation(self,original):
        @functools.wraps(original)
        def run(p,*args,**kwargs):
            return self.generation(original,p,*args,**kwargs)
        run._fdv_fast_switch=True
        return run
