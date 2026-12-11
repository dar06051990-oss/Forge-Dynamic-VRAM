"""Install or remove guarded bootstrap hooks. No model files or Forge settings deleted."""
from pathlib import Path
import sys
import json
import shutil
import os
import subprocess
import importlib.metadata

EXT=Path(__file__).resolve().parent
FORGE=EXT.parent.parent
FILE=FORGE/'modules_forge'/'initialization.py'
B1='    # >>> Forge Dynamic VRAM early hook >>>'
E1='    # <<< Forge Dynamic VRAM early hook <<<'
B2='    # >>> Forge Dynamic VRAM runtime hook >>>'
E2='    # <<< Forge Dynamic VRAM runtime hook <<<'
A1='    from backend import memory_management'
A2='    startup_timer.record("decompress tokenizers")'


def add_hooks(text):
    if B1 in text or B2 in text:
        if all(text.count(x)==1 for x in (B1,E1,B2,E2)):
            return text
        raise RuntimeError('Partial hook detected; restore original file first')
    if text.count(A1)!=1 or text.count(A2)!=1:
        raise RuntimeError('Unsupported Forge initialization.py layout; no files changed')
    early='\n'.join([B1,'    _forge_aimdo_boot = None','    try:','        import importlib.util as _aimdo_importlib','        from pathlib import Path as _AIMDOPath',f'        _aimdo_path = _AIMDOPath(__file__).resolve().parents[1] / "extensions" / {EXT.name!r} / "bootstrap.py"','        if _aimdo_path.is_file():','            _aimdo_spec = _aimdo_importlib.spec_from_file_location("_forge_aimdo_bootstrap", _aimdo_path)','            _forge_aimdo_boot = _aimdo_importlib.module_from_spec(_aimdo_spec)','            sys.modules[_aimdo_spec.name] = _forge_aimdo_boot','            _aimdo_spec.loader.exec_module(_forge_aimdo_boot)','            _forge_aimdo_boot.before_torch()','    except Exception as _aimdo_exc:','        raise RuntimeError("Forge Dynamic VRAM bootstrap failed; disable or uninstall the extension") from _aimdo_exc',E1,''])
    late='\n'.join([B2,'    if _forge_aimdo_boot is not None:','        _forge_aimdo_boot.after_torch()',E2])
    result=text.replace(A1,early+A1).replace(A2,A2+'\n'+late)
    compile(result,str(FILE),'exec')
    return result


def remove_hooks(text):
    for begin,end in ((B1,E1),(B2,E2)):
        if begin not in text and end not in text:
            continue
        if text.count(begin)!=1 or text.count(end)!=1:
            raise RuntimeError('Invalid hook markers; no files changed')
        start=text.index(begin);stop=text.index(end,start)+len(end)
        if text[stop:stop+1]=='\n':stop+=1
        text=text[:start]+text[stop:]
    compile(text,str(FILE),'exec')
    return text


def atomic_write(path,text):
    tmp=path.with_name(path.name+'.forge-aimdo.tmp')
    tmp.write_text(text,encoding='utf-8')
    os.replace(tmp,path)


def disable():
    config=FORGE/'config.json'
    if config.exists():
        data=json.loads(config.read_text(encoding='utf-8-sig'))
        data['forge_aimdo_experimental']=False
        atomic_write(config,json.dumps(data,ensure_ascii=False,indent=4)+'\n')
    print('AIMDO disabled for default config.json. Fully restart Forge.')


def main():
    if not FILE.is_file() or EXT.parent.name!='extensions':
        raise RuntimeError('Extract Forge-Dynamic-VRAM into Forge/ extensions/ first')
    command=sys.argv[1] if len(sys.argv)>1 else 'install'
    if command=='disable':
        disable();return
    old=FILE.read_text(encoding='utf-8-sig')
    if command=='uninstall':
        new=remove_hooks(old)
        if new!=old:atomic_write(FILE,new)
        disable()
        print('Bootstrap hooks removed. Existing packages and files retained.');return
    if command!='install':raise RuntimeError('Unknown command')
    new=add_hooks(old) # Verify before installing package or modifying source.
    try: installed=importlib.metadata.version('comfy-aimdo')
    except importlib.metadata.PackageNotFoundError:installed=None
    if installed!='0.6.0':
        # No torch or CUDA dependency replacements.
        cmd=['uv','pip','install','--python',sys.executable,'--no-deps','comfy-aimdo==0.6.0'] if shutil.which('uv') else [sys.executable,'-m','pip','install','--no-deps','comfy-aimdo==0.6.0']
        subprocess.run(cmd,check=True)
    if new!=old:
        backup=FILE.with_name(FILE.name+'.before-forge-aimdo.bak')
        if not backup.exists():shutil.copy2(FILE,backup)
        atomic_write(FILE,new)
    print('Installed. Start Forge normally, enable Settings > Forge Dynamic VRAM, Apply settings, CLOSE Forge and launch again.')

if __name__=='__main__':
    main()
