"""Settings UI; native mode remains untouched when the experimental engine is off."""
import sys
from modules import shared, script_callbacks

OPTION='forge_aimdo_experimental'
FAST_OPTION='forge_aimdo_fast_switch'


def bootstrap():
    return sys.modules.get('_forge_aimdo_bootstrap')


def active():
    return bool(getattr(bootstrap(),'active',False))


def settings():
    status=getattr(bootstrap(),'status','Not installed — restart Forge without --skip-install, or run Install.bat')
    info=shared.OptionInfo(False,'Dynamic VRAM (AIMDO)',section=('forge_aimdo','Forge Dynamic VRAM'),category_id='system')
    fast=bool(getattr(bootstrap(),'fast_ready',False))
    info.info('Current process: '+status+'. '+('Applies at next normal Generate; no restart.' if fast else 'Apply settings and fully restart Forge.'))
    mode=shared.OptionInfo(False,'Fast manager switching (test)',section=('forge_aimdo','Forge Dynamic VRAM'),category_id='system')
    mode.info('Enable once and fully restart. Thereafter use Dynamic VRAM (AIMDO) to switch at the next normal Generate. Native GPU Weights per Preset extension is suppressed in both modes for this session.')
    shared.opts.add_option(FAST_OPTION,mode)
    shared.opts.add_option(OPTION,info)
    if active() and not fast:
        native=shared.opts.data_labels.get('setting_allocated_vram')
        if native is not None and isinstance(native.component_args,dict):
            native.component_args={**native.component_args,'interactive':False}
            native.info('Inactive in AIMDO mode; saved value is preserved.')


if active() or getattr(bootstrap(),'fast_ready',False):
    from functools import wraps
    from modules import processing
    runtime=sys.modules['_forge_aimdo_runtime']
    if not getattr(bootstrap(),'fast_ready',False):
        runtime.install_sampler()

    def track_generation(original):
        @wraps(original)
        def run(p,*args,**kwargs):
            if not active() or runtime.PIN_CACHE is None:
                return original(p,*args,**kwargs)
            objects=getattr(p.sd_model,'forge_objects',None)
            roots=[]
            for name in ('unet','clip','vae'):
                component=getattr(objects,name,None)
                patcher=getattr(component,'patcher',component)
                root=getattr(patcher,'model',None)
                if root is not None:
                    roots.append(root)
            def denoiser():
                return getattr(getattr(p.sd_model,'forge_objects',None),'unet',None)
            with runtime.PIN_CACHE.generation(roots,denoiser):
                return original(p,*args,**kwargs)
        run._forge_dynamic_pins=True
        return run

    if not getattr(processing.process_images_inner,'_forge_dynamic_pins',False):
        processing.process_images_inner=track_generation(processing.process_images_inner)

    if getattr(bootstrap(),'fast_ready',False) and not getattr(processing.process_images,'_fdv_fast_switch',False):
        hot=bootstrap().hot
        old=processing.process_images
        new=hot.wrap_generation(old)
        from _forge_aimdo_hot_switch import rebind_aliases
        rebind_aliases([(old,new)])
        processing.process_images=new

script_callbacks.on_ui_settings(settings)

