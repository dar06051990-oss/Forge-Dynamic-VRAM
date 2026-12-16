import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch, Mock


class UnloadTests(unittest.TestCase):
    def setUp(self):
        self.engine = types.SimpleNamespace()
        self.sd = types.SimpleNamespace(model_data=types.SimpleNamespace(sd_model=self.engine))
        self.mm = types.SimpleNamespace(current_loaded_models=[], soft_empty_cache=Mock())
        self.processing = types.SimpleNamespace(
            StableDiffusionProcessing=type('P', (), dict(cached_c=[1], cached_uc=[2])),
            StableDiffusionProcessingTxt2Img=type('T', (), dict(cached_hr_c=[3], cached_hr_uc=[4])))
        self.sd.unload_model_weights = Mock()
        self.boot = types.SimpleNamespace(active=False, hot=None)
        self.worker = types.SimpleNamespace(run_and_wait_result=lambda fn: fn())
        modules = types.ModuleType('modules')
        modules.scripts = types.SimpleNamespace(Script=object, AlwaysVisible=object())
        modules.processing, modules.sd_models = self.processing, self.sd
        backend = types.ModuleType('backend')
        backend.memory_management = self.mm
        mf = types.ModuleType('modules_forge')
        mf.main_thread = self.worker
        self.modules = {'gradio': types.ModuleType('gradio'), 'modules': modules,
                        'backend': backend, 'modules_forge': mf,
                        'modules.call_queue': types.SimpleNamespace(queue_lock=threading.Lock()),
                        '_forge_aimdo_bootstrap': self.boot}
        self.patcher = patch.dict(sys.modules, self.modules)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        spec = importlib.util.spec_from_file_location('fdv_unload_test', Path(__file__).resolve().parents[1] / 'scripts/forge_unload_models.py')
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def test_native_full_unload_and_conditioning(self):
        self.assertIn('unloaded from VRAM and RAM', self.mod.unload_models())
        self.sd.unload_model_weights.assert_called_once()
        self.mm.soft_empty_cache.assert_called_once()
        self.assertEqual(self.processing.StableDiffusionProcessing.cached_c, [None]*3)
        self.assertEqual(self.processing.StableDiffusionProcessingTxt2Img.cached_hr_uc, [None]*3)

    def activate(self):
        self.boot.active = True
        self.boot.hot = types.SimpleNamespace(lock=threading.RLock(), depth=0)
        runtime = types.SimpleNamespace(STATES={}, LAYERS={}, TRANSFER=None,
            PENDING=types.SimpleNamespace(items=[]), PIN_CACHE=types.SimpleNamespace(frames=[], bytes=0, TOTAL_PINNED_MEMORY=0))
        sys.modules['_forge_aimdo_runtime'] = runtime
        self.addCleanup(sys.modules.pop, '_forge_aimdo_runtime', None)
        return runtime

    def test_aimdo_unload(self):
        self.activate()
        self.assertIn('unloaded from VRAM and RAM', self.mod.unload_on_forge_thread())
        self.sd.unload_model_weights.assert_called_once()
        self.assertTrue(self.boot.active)

    def test_active_generation_refused(self):
        runtime = self.activate()
        runtime.PIN_CACHE.frames.append(object())
        self.assertIn('generation is active', self.mod.unload_on_forge_thread())
        self.sd.unload_model_weights.assert_not_called()

    def test_retained_pin_reported(self):
        runtime = self.activate()
        runtime.PIN_CACHE.bytes = 1024
        self.assertIn('references remain', self.mod.unload_on_forge_thread())

    def test_retained_root_reported(self):
        root = type('Root', (), {})()
        self.engine.forge_objects = types.SimpleNamespace(unet=types.SimpleNamespace(model=root))
        self.assertIn('references remain', self.mod.unload_on_forge_thread())

    def test_worker_failure_is_not_success(self):
        self.worker.run_and_wait_result = lambda fn: None
        self.worker.last_exception = 'error'
        self.assertEqual(self.mod.unload_models(), 'Unload failed: error')

    def test_console_only(self):
        self.mod.gr.Info = Mock()
        self.mod.gr.Warning = Mock()
        for message in ('Forge models unloaded from VRAM and RAM.', 'Unload failed: error'):
            with patch.object(self.mod, 'unload_models', return_value=message) as unload:
                self.assertIsNone(self.mod.console_unload())
                unload.assert_called_once_with()
        self.mod.gr.Info.assert_not_called()
        self.mod.gr.Warning.assert_not_called()

    def test_compact_button_in_both_tabs(self):
        from unittest.mock import MagicMock
        self.mod.gr.Row = MagicMock()
        self.mod.gr.Button = Mock()
        for is_img2img, tab in ((False, 'txt2img'), (True, 'img2img')):
            self.assertEqual(self.mod.ForgeUnloadModels().ui(is_img2img), [])
            args, kwargs = self.mod.gr.Button.call_args
            self.assertEqual(args, ('⏏️',))
            self.assertEqual(kwargs['elem_id'], f'{tab}_fdv_unload')
            self.assertEqual(kwargs['scale'], 0)
            self.assertEqual(kwargs['size'], 'sm')
            self.assertEqual(kwargs['min_width'], 0)
            self.mod.gr.Button.return_value.click.assert_called_with(
                fn=self.mod.console_unload, inputs=[], outputs=[], show_progress='hidden')


if __name__ == '__main__':
    unittest.main()
