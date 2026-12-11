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


def before_torch():
    global control, requested, status
    from modules import launch_utils
    try:
        settings = json.loads(Path(launch_utils.args.ui_settings_file).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        settings = {}
    requested = settings.get(OPTION, False) is True
    if not requested:
        return
    if ROOT.name not in launch_utils.list_extensions(launch_utils.args.ui_settings_file):
        status = 'OFF — extension disabled in Forge'
        return
    if 'torch' in sys.modules:
        raise RuntimeError('AIMDO requested but torch already imported. Disable AIMDO and restart.')
    if os.name == 'nt' and sys.getwindowsversion().build < 22000:
        raise RuntimeError('AIMDO requires Windows 11 or supported Linux. Disable and restart.')
    from backend.args import args
    # Keep CUDA malloc async. Expandable segments was already handled by Forge
    # before this hook, so refuse that allocator rather than mixing it in.
    conflict = [x for x in ('cpu','expandable_segments') if getattr(args,x,False)]
    if conflict:
        raise RuntimeError('AIMDO incompatible arguments: '+', '.join(conflict)+'. Disable AIMDO or remove these arguments and restart.')
    ignored=[]
    for key,value in {'gpu_only':False,'highvram':False,'lowvram':False,'novram':False,
                      'disable_smart_memory':False,'reserve_vram':None,'cuda_stream':None,
                      'pin_shared_memory':False,'pynvml':False,'disable_mmap':False,
                      'mmap_torch_files':True,'cpu_text_enc':False,'cpu_vae':False,
                      'text_enc_device':None,'vae_device':None}.items():
        if hasattr(args,key) and getattr(args,key)!=value:
            setattr(args,key,value)
            ignored.append(key)
    if ignored:
        print('[Forge Dynamic VRAM] In-memory launch overrides (saved arguments untouched): '+', '.join(ignored))
    try:
        import comfy_aimdo.control as c
        if not c.init(simple_vram_headroom=1024**3, nvml_pressure=True):
            raise RuntimeError('AIMDO library did not initialize')
        control = c
        status = 'AIMDO library initialized; awaiting device initialization'
    except Exception as exc:
        raise RuntimeError(f'AIMDO unavailable: {exc}. Disable AIMDO and fully restart Forge.') from exc


def after_torch():
    global active, status
    if control is None:
        return
    import torch
    from backend import memory_management as mm
    if not mm.is_nvidia() or not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError('[Forge Dynamic VRAM] Unsupported GPU. Turn off forge_aimdo_experimental in config.json, then restart Forge.')
    if tuple(mm.torch_version_numeric or (0,0)) < (2,8):
        raise RuntimeError('[Forge Dynamic VRAM] Requires torch >= 2.8. Disable the experiment and restart.')
    device = mm.get_torch_device()
    if device.type != 'cuda':
        raise RuntimeError('[Forge Dynamic VRAM] Expected CUDA device. Disable the experiment and restart.')
    index = device.index if device.index is not None else torch.cuda.current_device()
    if not control.init_devices([(index, 0)]):
        raise RuntimeError('[Forge Dynamic VRAM] Native device initialization failed. Disable the experiment and fully restart Forge.')
    control.set_log_info()
    print('[Forge Dynamic VRAM] PyTorch allocator: ' + torch.cuda.memory.get_allocator_backend())
    pending_spec = importlib.util.spec_from_file_location('_forge_aimdo_pending', ROOT/'pending.py')
    pending = importlib.util.module_from_spec(pending_spec)
    sys.modules[pending_spec.name] = pending
    pending_spec.loader.exec_module(pending)
    for name in ('grouped','weights','quantized','filebacking','native_storage','dynamic_pins','lowvram_patch','combined','transfer','sampling'):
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
    from backend.text_processing._comfy import SDClipModel
    runtime.install(device, clip_class=SDClipModel)
    runtime.install_file_backing()
    active = True
    suppress_gpu_weights_extension()
    status = 'ENABLED — exclusive experimental model-patcher manager; no native fallback'
    print('[Forge Dynamic VRAM] ' + status)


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
            print('[Forge Dynamic VRAM] GPU Weights per Preset: disabled for this process')
            dummy=types.ModuleType(file.name)
            dummy.__file__=str(file)
            return dummy
        return original(path)
    load_module._aimdo_guard=True
    script_loading.load_module=load_module
