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
        with patch.object(m.importlib.metadata,'version',return_value='0.6.0'),patch.object(m.subprocess,'run') as run:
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
        with patch.object(m.importlib.metadata,'version',return_value='old'),patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=1,stdout='',stderr='failure')):
            with self.assertRaisesRegex(RuntimeError,'failure'):
                m.install(quiet=True)
        self.assertEqual(self.file.read_text(),self.original)

if __name__=='__main__':unittest.main()
