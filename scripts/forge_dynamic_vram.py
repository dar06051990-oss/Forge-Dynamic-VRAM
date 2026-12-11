"""Settings UI; native mode remains untouched when the experimental engine is off."""
import sys
from modules import shared, script_callbacks

OPTION='forge_aimdo_experimental'


def bootstrap():
    return sys.modules.get('_forge_aimdo_bootstrap')


def active():
    return bool(getattr(bootstrap(),'active',False))


def settings():
    status=getattr(bootstrap(),'status','Bootstrap not installed — run Install.bat first')
    info=shared.OptionInfo(False,'Dynamic VRAM (AIMDO) — experimental',section=('forge_aimdo','Forge Dynamic VRAM'),category_id='system')
    info.info('Current process: '+status+'. Apply settings and fully close/relaunch Forge (not Reload UI).')
    shared.opts.add_option(OPTION,info)
    if active():
        native=shared.opts.data_labels.get('setting_allocated_vram')
        if native is not None and isinstance(native.component_args,dict):
            native.component_args={**native.component_args,'interactive':False}
            native.info('Inactive in AIMDO mode; saved value is preserved.')


if active():
    from functools import wraps
    from modules import processing
    runtime=sys.modules['_forge_aimdo_runtime']
    runtime.install_sampler()

    def track_generation(original):
        @wraps(original)
        def run(p,*args,**kwargs):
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

script_callbacks.on_ui_settings(settings)

