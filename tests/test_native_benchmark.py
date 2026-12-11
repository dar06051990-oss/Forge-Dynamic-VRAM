import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("fdv_bench_test",ROOT/"native_benchmark.py")
bench=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class TestNativeBenchmark(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_root=bench.REPORT_ROOT
        bench.REPORT_ROOT=Path(self.temp.name)
        self.addCleanup(setattr,bench,"REPORT_ROOT",self.old_root)
        self.opts=types.SimpleNamespace(sd_model_checkpoint="old",forge_additional_modules=["old-te"],forge_unet_storage_dtype="Automatic")
        self.opts.set=lambda k,v:setattr(self.opts,k,v)
        self.state=types.SimpleNamespace(interrupted=False,skipped=False)
        self.mods=types.ModuleType("modules")
        self.forge=types.ModuleType("modules_forge")
        self.mods.shared=types.SimpleNamespace(opts=self.opts,state=self.state)
        self.mods.sd_models=types.SimpleNamespace(checkpoints_list={"old":1,"new":2},get_closet_checkpoint_match=lambda x:x)
        self.mods.infotext_utils=types.SimpleNamespace(create_override_settings_dict=lambda x: dict(x))
        self.main=types.SimpleNamespace(module_list={"new-te":"new-te"})
        self.main.checkpoint_change=lambda name,preset,**kw:self.opts.set("sd_model_checkpoint",name)
        self.main.modules_change=lambda names,preset,**kw:self.opts.set("forge_additional_modules",list(names))
        self.main.refresh_model_loading_parameters=lambda:None
        self.forge.main_entry=self.main
        self.networks=types.SimpleNamespace(available_networks={"LoraA":object(),"LoraB":object()})
        self.calls=[]
        self.hook=None
        def create(id_task,request,prompt,negative_prompt,prompt_styles,n_iter,batch_size,override_settings_texts,*args,force_enable_hr=False): pass
        def original(id_task,request,*args):
            self.calls.append((self.opts.sd_model_checkpoint,tuple(self.opts.forge_additional_modules),args))
            if self.hook:
                self.hook()
            return ("gallery",json.dumps({"all_seeds":[123],"seed":123,"steps":8}),"info")
        self.original=original
        self.mods.txt2img=types.SimpleNamespace(txt2img_function=original,txt2img_create_processing=create)
        self.mods.scripts=types.SimpleNamespace(scripts_txt2img=types.SimpleNamespace(alwayson_scripts=[
            types.SimpleNamespace(_fdv_benchmark_controls=True,args_from=1,args_to=10)]))
        context=patch.dict(sys.modules,{"modules":self.mods,"modules_forge":self.forge,"networks":self.networks})
        context.start();self.addCleanup(context.stop)
        class Monitor:
            def start(self): pass
            def finish(self): return {"ram_available_min_mib":6000,"process_rss_peak_mib":1200,"vram_system_used_peak_mib":10000,"memory_samples":3}
        context=patch.object(bench,"Monitor",Monitor)
        context.start();self.addCleanup(context.stop)
        bench.install()

    def args(self,enable=True,model="new",use_modules=True,mode=bench.MODES[2],runs=3,alt="different",styles=None,overrides=None):
        return ["main <lora:old:0.5>","bad <lora:old:1>",styles or [],8,2,overrides or [],0,
                enable,model,use_modules,["new-te"],mode,["LoraA","LoraB"],0.7,runs,alt]

    def run_native(self,**kw):
        return self.mods.txt2img.txt2img_function("task",None,*self.args(**kw))

    def report(self):
        reports=list(bench.REPORT_ROOT.glob("*/summary.json"))
        self.assertEqual(len(reports),1)
        return json.loads(reports[0].read_text())

    def test_normal_generation_untouched(self):
        a=self.args(enable=False)
        self.mods.txt2img.txt2img_function("task",None,*a)
        self.assertEqual(self.calls,[("old",("old-te",),tuple(a))])
        self.assertFalse(list(bench.REPORT_ROOT.iterdir()))

    def test_exact_native_runs_and_restore(self):
        out=self.run_native()
        self.assertEqual(len(self.calls),3)
        for model,mods,args in self.calls:
            self.assertEqual((model,mods),("new",("new-te",)))
            self.assertEqual(args[3:5],(1,2))
            self.assertIs(args[7],False)
            self.assertNotIn("<lora:old:",args[0]+args[1])
            self.assertIn("<lora:LoraA:0.7>",args[0])
        self.assertTrue(self.calls[1][2][0].startswith("different"))
        self.assertTrue(self.calls[2][2][0].startswith("main"))
        self.assertEqual(self.opts.sd_model_checkpoint,"old")
        self.assertEqual(self.opts.forge_additional_modules,["old-te"])
        self.assertEqual(out[0],"gallery")
        r=self.report()
        self.assertEqual(r["status"],"completed")
        self.assertEqual(r["completed"],3)
        self.assertIsNotNone(r["repeat_median_seconds"])

    def test_stop_after_second(self):
        self.hook=lambda:setattr(self.state,"interrupted",len(self.calls)==2)
        self.run_native(runs=6)
        self.assertEqual(len(self.calls),2)
        r=self.report()
        self.assertEqual(r["status"],"stopped")
        self.assertEqual(r["completed"],1)
        self.assertEqual(r["runs"][-1]["status"],"stopped")
        self.assertEqual(self.opts.sd_model_checkpoint,"old")

    def test_partial_report_error(self):
        def fail():
            if len(self.calls)==2: raise RuntimeError("fake error")
        self.hook=fail
        with self.assertRaisesRegex(RuntimeError,"fake error"): self.run_native(runs=5)
        r=self.report()
        self.assertEqual(r["status"],"error")
        self.assertEqual(r["completed"],1)
        self.assertEqual(r["runs"][-1]["status"],"error")
        self.assertEqual(self.opts.sd_model_checkpoint,"old")

    def test_current_model_no_switch(self):
        self.run_native(model=bench.CURRENT,use_modules=False,mode=bench.MODES[0],runs=1,alt="")
        self.assertEqual(self.calls[0][:2],("old",("old-te",)))
        self.assertEqual(self.calls[0][2][0],"main <lora:old:0.5>")

    def test_without_lora(self):
        self.run_native(mode=bench.MODES[1],runs=1)
        self.assertEqual(self.calls[0][2][0],"main")
        self.assertEqual(self.calls[0][2][1],"bad")

    def test_invalid_count(self):
        with self.assertRaises(ValueError): self.run_native(runs=101)
        self.assertFalse(self.calls)

    def test_styles_rejected(self):
        with self.assertRaises(ValueError): self.run_native(styles=["style"])
        self.assertFalse(self.calls)

    def test_model_override_rejected(self):
        with self.assertRaises(ValueError): self.run_native(overrides=[("sd_model_checkpoint","other")])
        self.assertFalse(self.calls)

    def test_bad_checkpoint_restores(self):
        with self.assertRaises(ValueError): self.run_native(model="missing")
        self.assertFalse(self.calls)
        self.assertEqual(self.opts.sd_model_checkpoint,"old")

    def test_user_change_not_overwritten(self):
        self.hook=lambda:self.opts.set("sd_model_checkpoint","user")
        with self.assertRaises(RuntimeError): self.run_native()
        self.assertEqual(self.opts.sd_model_checkpoint,"user")

    def test_script_selection_rejected(self):
        a=self.args();a[6]=2
        with self.assertRaises(ValueError):self.mods.txt2img.txt2img_function("task",None,*a)
        self.assertFalse(self.calls)

    def test_idempotent_install(self):
        f=self.mods.txt2img.txt2img_function
        bench.install()
        self.assertIs(f,self.mods.txt2img.txt2img_function)


if __name__=="__main__":
    unittest.main()
