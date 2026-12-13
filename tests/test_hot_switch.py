import importlib.util
from pathlib import Path
import types
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('fdv_hot_test',Path(__file__).resolve().parents[1]/'hot_switch.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class PatchTests(unittest.TestCase):
    def test_roundtrip_duplicate_dispatch_and_aliases(self):
        a,b=types.ModuleType('a'),types.ModuleType('b')
        def one():return 1
        def two():return 2
        def shared():return 3
        a.one=one;a.two=two;b.alias=one
        with patch.object(m,'forge_modules',return_value=[a,b]):
            p=m.PatchSet([(a,('one','two'))])
            a.one=shared;a.two=shared
            p.seal()
            self.assertIsNot(a.one,a.two)
            self.assertIs(b.alias,a.one)
            b.later=a.two
            self.assertEqual((a.one(),a.two()),(3,3))
            p.restore()
            self.assertIs(a.one,one)
            self.assertIs(a.two,two)
            self.assertIs(b.alias,one)
            self.assertIs(b.later,two)

    def test_external_hook_refuses_restore(self):
        a=types.ModuleType('a')
        a.fn=lambda:1
        with patch.object(m,'forge_modules',return_value=[a]):
            p=m.PatchSet([(a,('fn',))])
            a.fn=lambda:2
            p.seal()
            other=lambda:3
            a.fn=other
            with self.assertRaisesRegex(RuntimeError,'third-party hook'):
                p.restore()
            self.assertIs(a.fn,other)

    def test_switch_only_at_outer_generation(self):
        import sys
        boot=types.SimpleNamespace(OPTION='enabled',active=False,status='')
        modules=types.ModuleType('modules')
        modules.shared=types.SimpleNamespace(opts=types.SimpleNamespace(enabled=True))
        hot=m.HotSwitch(None,None)
        calls=[]
        def switch(wanted,p):
            calls.append(wanted);hot.active=wanted
        hot.switch=switch
        with patch.dict(sys.modules,{'modules':modules,'_forge_aimdo_bootstrap':boot}):
            def nested(p):
                modules.shared.opts.enabled=False
                return hot.generation(lambda p:42,p)
            self.assertEqual(hot.generation(nested,object()),42)
            self.assertEqual(calls,[True])
            self.assertEqual(hot.generation(lambda p:7,object()),7)
            self.assertEqual(calls,[True,False])
            self.assertFalse(boot.active)

if __name__=='__main__':unittest.main()
