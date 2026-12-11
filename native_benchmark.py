"""Finite benchmark of the actual Forge Neo txt2img UI entry point.

No synthetic processing object, extra GPU allocation, cache flush or memory policy.
The outer native queue and main_thread remain in charge.
"""
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
import csv
import inspect
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time
import uuid

import psutil

CURRENT = "__fdv_current__"
MODES = ("Как в промпте", "Без LoRA (удалить теги)", "Выбранные LoRA")
COUNT = 9
MIB = 1024**2
REPORT_ROOT = Path(__file__).resolve().parent / "benchmark-results"
TAG = re.compile(r"<lora:[^<>]*>", re.IGNORECASE)


def checkpoints():
    from modules import sd_models
    return sorted(sd_models.checkpoints_list.keys(), key=str.casefold)


def modules_list():
    from modules_forge import main_entry
    return sorted(getattr(main_entry, "module_list", {}).keys(), key=str.casefold)


def lora_list():
    # Forge's built-in LoRA extension owns the registry and search paths.
    m = sys.modules.get("networks")
    if m is None:
        return []
    found = set()
    for attr in ("available_networks", "available_loras"):
        reg = getattr(m, attr, None)
        if isinstance(reg, dict):
            found.update(k for k in reg if isinstance(k, str) and k and not re.search(r"[<>:\r\n]", k))
    return sorted(found, key=str.casefold)


def prompt_with_loras(prompt, mode, names, weight):
    if mode == MODES[0]:
        return prompt
    if mode not in MODES:
        raise ValueError("Unknown LoRA mode")
    clean = TAG.sub("", prompt).strip()
    if mode == MODES[1]:
        return clean
    if not names or not math.isfinite(float(weight)) or not -4 <= float(weight) <= 4:
        raise ValueError("Select LoRA(s) and a valid strength")
    if any(not isinstance(n, str) or not n or re.search(r"[<>:\r\n]", n) for n in names):
        raise ValueError("Invalid LoRA name")
    return " ".join([clean] + [f"<lora:{n}:{float(weight):g}>" for n in names]).strip()


def native_layout(create):
    params = list(inspect.signature(create).parameters.values())
    pos = []
    for p in params:
        if p.kind == p.VAR_POSITIONAL:
            break
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            raise RuntimeError("Unsupported Forge txt2img parameter layout")
        pos.append(p.name)
    else:
        raise RuntimeError("Forge txt2img has no script argument tail")
    if pos[:2] != ["id_task", "request"] or "prompt" not in pos or "n_iter" not in pos:
        raise RuntimeError("Unsupported Forge txt2img layout")
    return {n: i for i, n in enumerate(pos[2:])}, len(pos)-2


def controls_offset(runner, prefix):
    matches = [s for s in getattr(runner, "alwayson_scripts", [])
               if getattr(s, "_fdv_benchmark_controls", False)]
    if len(matches) != 1:
        return None
    s = matches[0]
    if s.args_to - s.args_from != COUNT or s.args_from < 1:
        raise RuntimeError("Invalid Forge Benchmark script argument layout")
    return prefix + s.args_from


def stopped(state):
    return bool(getattr(state, "interrupted", False) or getattr(state, "skipped", False))


class Monitor:
    """Read-only polling; NVML is optional, never call CUDA from this thread."""
    def __init__(self):
        self.done = threading.Event()
        self.process = psutil.Process()
        self.min_ram = None
        self.max_rss = None
        self.max_vram = None
        self.nvml = None
        self.handle = None
        self.samples = 0

    def start(self):
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nvml = nv
            if nv.nvmlDeviceGetCount() == 1:
                self.handle = nv.nvmlDeviceGetHandleByIndex(0)
            else:
                import torch
                prop = torch.cuda.get_device_properties(torch.cuda.current_device())
                uid = getattr(prop, "uuid", None)
                if uid:
                    self.handle = nv.nvmlDeviceGetHandleByUUID(str(uid))
        except Exception:
            self.handle = None
        self.sample()
        self.thread = threading.Thread(target=self.loop, name="FDV-BenchmarkMonitor", daemon=True)
        self.thread.start()

    def sample(self):
        try:
            a = psutil.virtual_memory().available / MIB
            rss = self.process.memory_info().rss / MIB
            self.min_ram = a if self.min_ram is None else min(a, self.min_ram)
            self.max_rss = rss if self.max_rss is None else max(rss, self.max_rss)
            self.samples += 1
        except Exception:
            pass
        if self.handle is not None:
            try:
                used = self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / MIB
                self.max_vram = used if self.max_vram is None else max(used, self.max_vram)
            except Exception:
                pass

    def loop(self):
        while not self.done.wait(0.25):
            self.sample()

    def finish(self):
        self.done.set()
        if hasattr(self, "thread"):
            self.thread.join()
        self.sample()
        if self.nvml is not None:
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass
        return {k: round(v, 2) if v is not None else None for k, v in
                (("ram_available_min_mib", self.min_ram), ("process_rss_peak_mib", self.max_rss),
                 ("vram_system_used_peak_mib", self.max_vram))} | {"memory_samples": self.samples}


def snapshot(opts):
    return (getattr(opts, "sd_model_checkpoint", None),
            tuple(getattr(opts, "forge_additional_modules", []) or []))


@contextmanager
def temporary_model(model, use_modules, selected_modules):
    from modules import sd_models, shared
    from modules_forge import main_entry as main
    old = snapshot(shared.opts)
    changed = False
    expected = old
    try:
        if model != CURRENT:
            if model not in sd_models.checkpoints_list:
                raise ValueError("Checkpoint is no longer in Forge's list")
            # These are the same callbacks as the native Forge top selectors.
            if sd_models.get_closet_checkpoint_match(model) != sd_models.get_closet_checkpoint_match(old[0] or ""):
                changed = True
                main.checkpoint_change(model, None, save=False, refresh=False)
        if use_modules:
            if any(m not in main.module_list for m in selected_modules):
                raise ValueError("VAE/text encoder is no longer in Forge's list")
            if sorted(str(main.module_list[m]) for m in selected_modules) != sorted(str(m) for m in old[1]):
                changed = True
                main.modules_change(selected_modules, None, save=False, refresh=False)
        if changed:
            main.refresh_model_loading_parameters()
        expected = snapshot(shared.opts)
        yield expected
    finally:
        if changed:
            # A change made by the user during a series must not be overwritten.
            # During setup failure expected is updated only after setup completes;
            # still restore if the current selection is one we just installed.
            cur = snapshot(shared.opts)
            if cur == expected or expected == old:
                shared.opts.set("sd_model_checkpoint", old[0])
                shared.opts.set("forge_additional_modules", list(old[1]))
                main.refresh_model_loading_parameters()
            else:
                print("[FDV Benchmark] Forge selection changed during series; not restoring over it.")


def result_info(result):
    if isinstance(result, (tuple, list)):
        for item in result:
            if not isinstance(item, str) or not item.startswith("{"):
                continue
            try:
                obj = json.loads(item)
            except (ValueError, TypeError):
                continue
            if isinstance(obj, dict) and ("all_seeds" in obj or "seed" in obj):
                return {k: obj.get(k) for k in ("seed", "all_seeds", "width", "height", "steps",
                    "sampler_name", "scheduler", "cfg_scale", "sd_model_name", "sd_model_hash") if k in obj}
    return {}


def write_report(folder, report):
    times = [r["seconds"] for r in report["runs"] if r["status"] == "ok"]
    report["completed"] = len(times)
    report["first_seconds"] = times[0] if times else None
    report["repeat_median_seconds"] = round(statistics.median(times[1:]), 3) if len(times)>1 else None
    tmp = folder / "summary.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, folder / "summary.json")
    keys = ("run", "status", "seconds", "ram_available_min_mib", "process_rss_peak_mib",
            "vram_system_used_peak_mib", "memory_samples", "seed", "error")
    tmp = folder / "runs.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", delimiter=";")
        writer.writeheader()
        writer.writerows(report["runs"])
    os.replace(tmp, folder / "runs.csv")


def run_series(original, id_task, request, args, index, offset):
    from modules import shared, infotext_utils
    enabled, model, use_modules, selected_modules, mode, names, weight, count, alt_prompt = args[offset:offset+COUNT]
    count_int = int(count)
    if count_int != count or not 1 <= count_int <= 100:
        raise ValueError("Benchmark: 1–100 runs")
    names = list(names or [])
    selected_modules = list(selected_modules or [])
    if mode == MODES[2] and any(n not in lora_list() for n in names):
        raise ValueError("Selected LoRA is not in Forge's registry; refresh the list")
    if mode != MODES[0] and "prompt_styles" in index and args[index["prompt_styles"]]:
        raise ValueError("Benchmark: remove active Styles before using a LoRA override (styles may add LoRA tags)")
    overrides = args[index["override_settings_texts"]] if "override_settings_texts" in index else []
    parsed = infotext_utils.create_override_settings_dict(overrides or [])
    if any(k in parsed for k in ("sd_model_checkpoint", "forge_additional_modules", "forge_unet_storage_dtype")):
        raise ValueError("Benchmark: remove model/module/dtype overrides in the native Override settings panel")
    prompt = args[index["prompt"]]
    if not isinstance(prompt, str):
        raise ValueError("Benchmark supports txt2img string prompts only")
    normal_prompt = prompt_with_loras(prompt, mode, names, weight)
    alt = prompt_with_loras(alt_prompt, mode, names, weight) if alt_prompt and alt_prompt.strip() else None
    # Native batch size and the remaining controls are unchanged. Each run is a
    # new normal txt2img call with native batch count=1.
    native = list(args)
    native[offset] = False
    native[index["n_iter"]] = 1
    if mode != MODES[0] and "negative_prompt" in index and isinstance(native[index["negative_prompt"]], str):
        native[index["negative_prompt"]] = TAG.sub("", native[index["negative_prompt"]]).strip()
    if mode != MODES[0]:
        for key in ("hr_prompt", "hr_negative_prompt"):
            if key in index and isinstance(native[index[key]], str) and native[index[key]].strip():
                native[index[key]] = (prompt_with_loras(native[index[key]], mode, names, weight)
                                      if key == "hr_prompt" else TAG.sub("", native[index[key]]).strip())
    state = shared.state
    folder = REPORT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    boot = sys.modules.get("_forge_aimdo_bootstrap")
    report = {"version": "0.0.28", "started": datetime.now().isoformat(),
              "engine": "AIMDO" if getattr(boot, "active", False) else "Forge native",
              "requested_runs": count_int, "requested_model": model,
              "requested_modules": selected_modules if use_modules else None,
              "lora_mode": mode, "loras": names, "lora_strength": weight,
              "prompt": normal_prompt, "alternate_prompt": alt, "status": "running", "runs": [],
              "ui_parameters": {k: args[i] for k, i in index.items() if k != "prompt"},
              "memory_sampling_interval_seconds": 0.25,
              "notes": "Full native txt2img calls; first run may already be warm; no forced cache reset. "
                       "VRAM is total device usage via NVML, null if unavailable. "
                       "Sampled minima/peaks may miss brief transients."}
    write_report(folder, report)
    print(f"[FDV Benchmark] Report: {folder}")
    last = None
    try:
        with temporary_model(model, use_modules, selected_modules) as expected:
            report["actual_checkpoint"], report["actual_modules"] = expected
            report["dtype"] = getattr(shared.opts, "forge_unet_storage_dtype", None)
            write_report(folder, report)
            for i in range(count_int):
                if stopped(state):
                    report["status"] = "stopped"
                    break
                if snapshot(shared.opts) != expected:
                    raise RuntimeError("Forge model/modules changed during benchmark")
                native[index["prompt"]] = alt if alt is not None and i % 2 else normal_prompt
                report["current_run"] = i+1
                write_report(folder, report)
                print(f"[FDV Benchmark] {i+1}/{count_int}: {expected[0]}")
                # Do not keep previous galleries alive while the next run executes.
                last = None
                mon = Monitor()
                row = {"run": i+1, "status": "ok"}
                mon.start()
                t0 = time.perf_counter()
                try:
                    last = original(id_task, request, *native)
                    row.update(result_info(last))
                    if stopped(state):
                        row["status"] = "stopped"
                    elif snapshot(shared.opts) != expected:
                        raise RuntimeError("Forge model/modules changed during generation")
                except BaseException as exc:
                    row["status"] = "error"
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    row["seconds"] = round(time.perf_counter()-t0, 3)
                    row.update(mon.finish())
                    report["runs"].append(row)
                    write_report(folder, report)
                    print(f"[FDV Benchmark] run {i+1}: {row['status']}; {row['seconds']} s; "
                          f"RAM min {row['ram_available_min_mib']} MiB; VRAM peak {row['vram_system_used_peak_mib']} MiB")
                if row["status"] != "ok":
                    report["status"] = "stopped"
                    break
            else:
                report["status"] = "completed"
    except BaseException as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["current_run"] = None
        report["finished"] = datetime.now().isoformat()
        write_report(folder, report)
        print(f"[FDV Benchmark] {report['status']}: {report['completed']}/{count_int}. "
              f"Repeat median: {report['repeat_median_seconds']} s. {folder}")
    if last is None:
        raise RuntimeError(f"Benchmark stopped before a result. Report: {folder}")
    return last


def install():
    from modules import scripts, txt2img
    original = txt2img.txt2img_function
    if getattr(original, "_fdv_native_benchmark", False):
        return
    index, prefix = native_layout(txt2img.txt2img_create_processing)

    @wraps(original)
    def wrapped(id_task, request, *args):
        offset = controls_offset(scripts.scripts_txt2img, prefix)
        if offset is None or offset >= len(args) or args[offset] is not True:
            return original(id_task, request, *args)
        if len(args) < offset+COUNT:
            raise RuntimeError("Benchmark: incomplete UI arguments")
        if args[prefix] not in (0, None):
            raise ValueError("Benchmark: set the native Script dropdown to None")
        return run_series(original, id_task, request, args, index, offset)

    wrapped._fdv_native_benchmark = True
    txt2img.txt2img_function = wrapped
    print("[FDV Benchmark] Native txt2img integration ready")
