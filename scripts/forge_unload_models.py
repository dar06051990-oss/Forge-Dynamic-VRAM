"""Manual full unload of Forge-managed models, in either memory mode."""
import gc
import sys
import weakref
from contextlib import nullcontext

import gradio as gr
from modules import scripts

PREFIX = '[Forge Dynamic VRAM] '


def model_roots(sd_models, mm, runtime):
    refs = {}

    def add(root):
        if root is not None:
            try:
                refs[id(root)] = weakref.ref(root)
            except TypeError:
                pass

    if runtime is not None:
        for root in runtime.STATES:
            add(root)
    for record in mm.current_loaded_models:
        add(getattr(getattr(record, 'model', None), 'model', None))
    engine = sd_models.model_data.sd_model
    for key in ('forge_objects', 'forge_objects_original', 'forge_objects_after_applying_lora'):
        objects = getattr(engine, key, None)
        for name in ('unet', 'clip', 'vae'):
            component = getattr(objects, name, None)
            patcher = getattr(component, 'patcher', component)
            add(getattr(patcher, 'model', None))
    return list(refs.values())


def clear_conditioning(processing):
    for cls, names in (
        (processing.StableDiffusionProcessing, ('cached_c', 'cached_uc')),
        (processing.StableDiffusionProcessingTxt2Img, ('cached_hr_c', 'cached_hr_uc')),
    ):
        for name in names:
            if hasattr(cls, name):
                setattr(cls, name, [None, None, None])


def unload_on_forge_thread():
    """Use Forge's unload API, not an allocator-only cache flush."""
    from backend import memory_management as mm
    from modules import processing, sd_models

    boot = sys.modules.get('_forge_aimdo_bootstrap')
    runtime = sys.modules.get('_forge_aimdo_runtime') if getattr(boot, 'active', False) else None
    hot = getattr(boot, 'hot', None)
    with hot.lock if hot is not None else nullcontext():
        if getattr(hot, 'depth', 0) or (runtime is not None and runtime.PIN_CACHE is not None and runtime.PIN_CACHE.frames):
            return 'Cannot unload while generation is active.'
        refs = model_roots(sd_models, mm, runtime)
        clear_conditioning(processing)
        # Drops the actual checkpoint, resets the model hash and calls the
        # currently selected manager's full-unload path (including AIMDO).
        sd_models.unload_model_weights()
        gc.collect()
        mm.soft_empty_cache()
        gc.collect()
        retained = bool(mm.current_loaded_models) or any(ref() is not None for ref in refs)
        if runtime is not None:
            cache = runtime.PIN_CACHE
            retained = retained or bool(runtime.STATES or runtime.LAYERS or runtime.TRANSFER is not None or runtime.PENDING.items)
            retained = retained or bool(cache is not None and (cache.bytes or cache.TOTAL_PINNED_MEMORY))
        if retained:
            return 'Unload requested, but some model references remain. An extension may still hold weights.'
        return 'Forge models unloaded from VRAM and RAM.'


def unload_models():
    # Use the same queue and worker as normal txt2img/img2img. Never unload
    # concurrently with a queued Forge generation or switch managers here.
    from modules.call_queue import queue_lock
    from modules_forge import main_thread
    try:
        with queue_lock:
            result = main_thread.run_and_wait_result(unload_on_forge_thread)
        if not isinstance(result, str):
            result = 'Unload failed: ' + str(getattr(main_thread, 'last_exception', None) or 'No result')
    except Exception as exc:
        result = f'Unload failed: {type(exc).__name__}: {exc}'
    print(PREFIX + result)
    return result


def console_unload():
    # The worker already reports success, retained references or errors to stdout.
    unload_models()


class ForgeUnloadModels(scripts.Script):
    section = 'batch'

    def title(self):
        return 'Forge Dynamic VRAM — Unload Models'

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        tab = 'img2img' if is_img2img else 'txt2img'
        with gr.Row(elem_id=f'{tab}_fdv_unload_row'):
            button = gr.Button('⏏️', elem_id=f'{tab}_fdv_unload',
                               size='sm', scale=0, min_width=0, variant='secondary',
                               tooltip='Unload Forge-managed models from VRAM and RAM after the current generation. The next Generate reloads them.')
        button.click(fn=console_unload, inputs=[], outputs=[], show_progress='hidden')
        return []
