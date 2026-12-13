"""Install or remove guarded bootstrap hooks. No model files or Forge settings deleted."""
from pathlib import Path
import sys
import json
import shutil
import os
import subprocess
import importlib.metadata
import tempfile

# Forge itself manages torch, comfy-kitchen and safetensors. Only install
# our own dependency and repair missing ordinary runtime dependencies.
AIMDO_VERSION='0.6.0'
REQUIRED_FORGE_PACKAGES=('torch','comfy-kitchen','safetensors')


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
        if not all(text.count(x)==1 for x in (B1,E1,B2,E2)):
            raise RuntimeError('Partial hook detected; restore original file first')
        # A GitHub ZIP may use a different extension folder name.
        if f'/ "extensions" / {EXT.name!r} / "bootstrap.py"' in text:
            return text
        text=remove_hooks(text)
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


def archive_test_tools():
    # Upgrades unpacked over a test build may still contain the old UI script.
    # Preserve it, the old documentation and benchmark code outside scripts/.
    # Never remove benchmark-results, config or model files.
    legacy=('scripts/forge_dynamic_vram_benchmark.py','native_benchmark.py',
            'BENCHMARK_RU.txt','NF4_TEST.md','tests/test_native_benchmark.py')
    present=[EXT/name for name in legacy if (EXT/name).is_file()]
    if not present:
        return
    root=EXT/'test-build-backup'
    root.mkdir(exist_ok=True)
    backup=Path(tempfile.mkdtemp(prefix='legacy-',dir=root))
    for path in present:
        dest=backup/path.relative_to(EXT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(path),str(dest))


def check_location():
    if not FILE.is_file() or EXT.parent.name!='extensions':
        raise RuntimeError('Extract Forge-Dynamic-VRAM directly into Forge/extensions first')


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def dependency_plan():
    # Torch/CK/safetensors are Forge's own pinned stack. The standard Forge
    # launcher installs them before running extension installers. Never
    # choose a replacement CUDA build or CK ABI on behalf of Forge.
    missing=[name for name in REQUIRED_FORGE_PACKAGES if version(name) is None]
    if missing:
        raise RuntimeError('Forge prerequisites missing: '+', '.join(missing)+
                           '. Start Forge with its normal dependency installation enabled.')
    packages=[]
    if version('comfy-aimdo')!=AIMDO_VERSION:
        packages.append('comfy-aimdo=='+AIMDO_VERSION)
    if version('psutil') is None:
        packages.append('psutil')
    return packages


def install_packages(packages,quiet):
    if not packages:
        return
    commands=[]
    if shutil.which('uv'):
        commands.append(['uv','pip','install','--python',sys.executable,'--no-deps',*packages])
    commands.append([sys.executable,'-m','pip','install','--no-deps',*packages])
    failures=[]
    for cmd in commands:
        try:
            result=subprocess.run(cmd,capture_output=True,text=True,errors='replace')
        except OSError as exc:
            failures.append(str(exc))
            continue
        if result.returncode==0:
            return
        failures.append(result.stdout+'\n'+result.stderr)
    raise RuntimeError('Dependency installation failed:\n'+'\n'.join(failures))


def install(quiet=False):
    check_location()
    old=FILE.read_text(encoding='utf-8-sig')
    new=add_hooks(old) # Verify before installing package or modifying source.
    packages=dependency_plan()
    changed=bool(packages) or new!=old
    install_packages(packages,quiet)
    # Check metadata again before enabling the early bootstrap.
    if dependency_plan():
        raise RuntimeError('Dependencies still missing after installation')
    if new!=old:
        backup=FILE.with_name(FILE.name+'.before-forge-aimdo.bak')
        if not backup.exists():shutil.copy2(FILE,backup)
        atomic_write(FILE,new)
    archive_test_tools()
    if not quiet or changed:
        print('[Forge Dynamic VRAM] Installed. Restart Forge if it is already running.')


def main():
    check_location()
    command=sys.argv[1] if len(sys.argv)>1 else 'install'
    if command=='disable':
        disable();return
    if command=='uninstall':
        old=FILE.read_text(encoding='utf-8-sig')
        new=remove_hooks(old)
        if new!=old:atomic_write(FILE,new)
        disable()
        print('Bootstrap hooks removed. Existing packages and files retained.');return
    if command!='install':raise RuntimeError('Unknown command')
    install()

if __name__=='__main__':
    main()
