"""Experimental early bootstrap for Forge Neo. GPL-3.0-or-later."""
import json
from pathlib import Path
import sys
import os
import importlib.util
import logging
import types

ROOT = Path(__file__).resolve().parent
OPTION = 'forge_aimdo_experimental'
active = False
requested = False
status = 'OFF — Forge native memory manager'
control = None
FAST_OPTION = 'forge_aimdo_fast_switch'
fast_requested = False
fast_ready = False
hot = None


def before_torch():
    global control, requested, status, fast_requested
    from modules import launch_utils
    try:
        settings = json.loads(Path(launch_utils.args.ui_settings_file).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        settings = {}
    requested = settings.get(OPTION, False) is True
    fast_requested = settings.get(FAST_OPTION, False) is True
    if not requested and not fast_requested:
        return
    if ROOT.name not in launch_utils.list_extensions(launch_utils.args.ui_settings_file):
        status = 'OFF — extension disabled in Forge'
        fast_requested = False
        return
    if 'torch' in sys.modules or (os.name == 'nt' and sys.getwindowsversion().build < 22000):
        if requested:
            raise RuntimeError('AIMDO needs early initialization on a supported OS. Disable AIMDO and restart.')
        fast_requested = False
        status = 'OFF — fast switching unavailable (early initialization / OS)'
        print('[Forge Dynamic VRAM] '+status)
        return
    from backend.args import args
    # Keep CUDA malloc async. Expandable segments was already handled by Forge
    # before this hook, so refuse that allocator rather than mixing it in.
    conflict = [x for x in ('cpu','expandable_segments') if getattr(args,x,False)]
    if conflict:
        if requested:
            raise RuntimeError('AIMDO incompatible arguments: '+', '.join(conflict)+'. Disable AIMDO or remove these arguments and restart.')
        fast_requested = False
        status = 'OFF — fast switching incompatible with '+', '.join(conflict)
        print('[Forge Dynamic VRAM] '+status)
        return
    overrides = {'gpu_only':False,'highvram':False,'lowvram':False,'novram':False,
                      'disable_smart_memory':False,'reserve_vram':None,'cuda_stream':None,
                      'pin_shared_memory':False,'pynvml':False,'disable_mmap':False,
                      'mmap_torch_files':True,'cpu_text_enc':False,'cpu_vae':False,
                      'text_enc_device':None,'vae_device':None}
    # Fast mode must start Forge with its genuine native import-time defaults.
    # Refuse non-default startup memory options rather than attempting to
    # reconstruct already-derived globals. mmap_torch_files is reversible.
    conflicts = [key for key,value in overrides.items()
                 if key != 'mmap_torch_files' and hasattr(args,key) and getattr(args,key)!=value]
    if fast_requested and conflicts:
        print('[Forge Dynamic VRAM] Fast switching unavailable with: '+', '.join(conflicts))
        fast_requested = False
        if not requested:
            return
    if not fast_requested:
        for key,value in overrides.items():
            if hasattr(args,key):
                setattr(args,key,value)
    try:
        import comfy_aimdo.control as c
        if not c.init(simple_vram_headroom=1024**3, nvml_pressure=True):
            raise RuntimeError('AIMDO library did not initialize')
        control = c
        status = 'AIMDO library initialized; awaiting device initialization'
    except Exception as exc:
        if requested:
            raise RuntimeError(f'AIMDO unavailable: {exc}. Disable AIMDO and fully restart Forge.') from exc
        fast_requested = False
        status = 'OFF — fast switching unavailable'
        print('[Forge Dynamic VRAM] Fast switching unavailable: '+str(exc))


def after_torch():
    global active, status, fast_ready, hot
    if control is None:
        return
    import torch
    from backend import memory_management as mm
    if not mm.is_nvidia() or not torch.cuda.is_available() or torch.version.hip or tuple(mm.torch_version_numeric or (0,0)) < (2,8):
        if requested:
            raise RuntimeError('[Forge Dynamic VRAM] Requires supported NVIDIA CUDA GPU and torch >= 2.8. Disable and restart.')
        status = 'OFF — fast switching unsupported on this GPU/PyTorch'
        print('[Forge Dynamic VRAM] '+status)
        return
    device = mm.get_torch_device()
    if device.type != 'cuda':
        raise RuntimeError('[Forge Dynamic VRAM] Expected CUDA device. Disable the experiment and restart.')
    index = device.index if device.index is not None else torch.cuda.current_device()
    if hasattr(control, 'set_log_warning'):
        control.set_log_warning()
    if not control.init_devices([(index, 0)]):
        if requested:
            raise RuntimeError('[Forge Dynamic VRAM] Native device initialization failed. Disable the experiment and fully restart Forge.')
        status = 'OFF — fast switching device initialization failed'
        print('[Forge Dynamic VRAM] '+status)
        return
    pending_spec = importlib.util.spec_from_file_location('_forge_aimdo_pending', ROOT/'pending.py')
    pending = importlib.util.module_from_spec(pending_spec)
    sys.modules[pending_spec.name] = pending
    pending_spec.loader.exec_module(pending)
    for name in ('grouped','weights','quantized','bnb_nf4','filebacking','native_storage','dynamic_pins','lowvram_patch','combined','transfer','sampling'):
        helper = importlib.util.spec_from_file_location('_forge_aimdo_'+name, ROOT/(name+'.py'))
        module = importlib.util.module_from_spec(helper)
        sys.modules[helper.name] = module
        helper.loader.exec_module(module)
    spec = importlib.util.spec_from_file_location('_forge_aimdo_runtime',ROOT/'runtime.py')
    runtime = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runtime
    spec.loader.exec_module(runtime)
    # Native allocation and numerical smoke test before any model hooks.
    runtime.probe(device)
    runtime.packed_probe(device)
    runtime.fp8_probe(device)
    if fast_requested:
        spec = importlib.util.spec_from_file_location('_forge_aimdo_hot_switch', ROOT/'hot_switch.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        hot = module.HotSwitch(runtime, device)
        fast_ready = True
        suppress_gpu_weights_extension()
        status = 'Fast switching ready — requested mode applies at the next normal generation'
        print('[Forge Dynamic VRAM] v0.0.29-fast-test1: '+status)
        return
    from backend.text_processing._comfy import SDClipModel
    runtime.install(device, clip_class=SDClipModel)
    runtime.install_file_backing()
    active = True
    suppress_gpu_weights_extension()
    status = 'ENABLED — AIMDO (exclusive for supported weights)'
    print('[Forge Dynamic VRAM] v0.0.29-fast-test1: AIMDO enabled')


def suppress_gpu_weights_extension():
    # Installed scripts are loaded later by Forge. Suppress the exact preset
    # extension entry script for this process only, regardless of folder name.
    from modules import script_loading
    original=script_loading.load_module
    if getattr(original,'_aimdo_guard',False):
        return
    def load_module(path):
        file=Path(path).resolve()
        if file.name.lower()=='gpu_weights_per_preset.py' and file.parent.name.lower()=='scripts' and file.parent.parent.parent==ROOT.parent:
            dummy=types.ModuleType(file.name)
            dummy.__file__=str(file)
            return dummy
        return original(path)
    load_module._aimdo_guard=True
    script_loading.load_module=load_module
