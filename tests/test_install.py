import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('fdv_manage_test', Path(__file__).resolve().parents[1]/'manage.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class InstallTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        ext=root/'extensions'/'Forge-Dynamic-VRAM'
        ext.mkdir(parents=True)
        file=root/'modules_forge'/'initialization.py'
        file.parent.mkdir()
        self.original='import sys\ndef initialize_forge():\n    from backend import memory_management\n    startup_timer.record("decompress tokenizers")\n'
        file.write_text(self.original)
        self.ext,self.file,self.root=ext,file,root
        patcher=patch.multiple(m,EXT=ext,FORGE=root,FILE=file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_hooks_idempotent_and_reversible(self):
        s=m.add_hooks(self.original)
        self.assertEqual(m.add_hooks(s),s)
        self.assertEqual(m.remove_hooks(s),self.original)
        with patch.object(m,'EXT',self.ext.with_name('Renamed')):
            t=m.add_hooks(s)
            self.assertIn("'Renamed'",t)
            self.assertEqual(m.remove_hooks(t),self.original)

    def test_automatic_install_and_archive(self):
        script=self.ext/'scripts'/'forge_dynamic_vram_benchmark.py'
        script.parent.mkdir()
        script.write_text('old benchmark')
        report=self.ext/'benchmark-results'/'report.json'
        report.parent.mkdir()
        report.write_text('{}')
        with patch.object(m,'version',side_effect=lambda name: '0.6.0' if name=='comfy-aimdo' else '1.0'),patch.object(m.subprocess,'run') as run:
            m.install(quiet=True)
            out=io.StringIO()
            with contextlib.redirect_stdout(out):
                m.install(quiet=True)
            self.assertEqual(out.getvalue(),'')
            run.assert_not_called()
        self.assertFalse(script.exists())
        self.assertEqual(report.read_text(),'{}')
        self.assertEqual(len(list((self.ext/'test-build-backup').rglob(script.name))),1)
        self.assertEqual(m.remove_hooks(self.file.read_text()),self.original)
        self.assertEqual(self.file.with_name(self.file.name+'.before-forge-aimdo.bak').read_text(),self.original)

    def test_failed_install_keeps_original(self):
        from types import SimpleNamespace
        with patch.object(m,'version',return_value='old'),patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=1,stdout='',stderr='failure')):
            with self.assertRaisesRegex(RuntimeError,'failure'):
                m.install(quiet=True)
        self.assertEqual(self.file.read_text(),self.original)

    def test_missing_dependencies_installed_only_once(self):
        from types import SimpleNamespace
        installed={'torch':'2.15.0+cu134','comfy-kitchen':'0.2.43','safetensors':'0.8.0'}
        calls=[]
        def run(cmd,**kwargs):
            calls.append(cmd)
            installed.update({'comfy-aimdo':'0.6.0','psutil':'7.2.2'})
            return SimpleNamespace(returncode=0,stdout='',stderr='')
        with patch.object(m,'version',side_effect=installed.get),patch.object(m.shutil,'which',return_value=None),patch.object(m.subprocess,'run',side_effect=run):
            m.install(quiet=True)
            m.install(quiet=True)
        self.assertEqual(len(calls),1)
        self.assertIn('--no-deps',calls[0])
        self.assertEqual(calls[0][-2:],['comfy-aimdo==0.6.0','psutil'])
        self.assertEqual(installed['torch'],'2.15.0+cu134')
        self.assertEqual(installed['comfy-kitchen'],'0.2.43')

    def test_uv_failure_falls_back_to_pip(self):
        from types import SimpleNamespace
        failed=SimpleNamespace(returncode=1,stdout='',stderr='uv failed')
        ok=SimpleNamespace(returncode=0,stdout='',stderr='')
        with patch.object(m.shutil,'which',return_value='uv'),patch.object(m.subprocess,'run',side_effect=[failed,ok]) as run:
            m.install_packages(['comfy-aimdo==0.6.0'],True)
        self.assertEqual(run.call_count,2)
        self.assertEqual(run.call_args_list[1].args[0][:3],[m.sys.executable,'-m','pip'])

    def test_missing_forge_stack_not_replaced(self):
        with patch.object(m,'version',side_effect=lambda name: None if name=='torch' else '1.0'),patch.object(m.subprocess,'run') as run:
            with self.assertRaisesRegex(RuntimeError,'Forge prerequisites missing'):
                m.install(quiet=True)
        run.assert_not_called()
        self.assertEqual(self.file.read_text(),self.original)

if __name__=='__main__':unittest.main()
