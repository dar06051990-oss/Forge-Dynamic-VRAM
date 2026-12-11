"""Native Forge txt2img Benchmark controls (available in both memory modes)."""
import importlib.util
from pathlib import Path
import sys
import gradio as gr
from modules import scripts, script_callbacks

name = "_forge_aimdo_native_benchmark"
if name not in sys.modules:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "native_benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules[name] = bench
    spec.loader.exec_module(bench)
else:
    bench = sys.modules[name]


class Script(scripts.Script):
    _fdv_benchmark_controls = True

    def title(self):
        return "Forge Dynamic VRAM Benchmark"

    def show(self, is_img2img):
        return False if is_img2img else scripts.AlwaysVisible

    def ui(self, is_img2img):
        if is_img2img:
            return []
        def models():
            return [("Текущая модель Forge", bench.CURRENT)] + [(n, n) for n in bench.checkpoints()]
        with gr.Accordion("Dynamic VRAM — Benchmark", open=False):
            gr.Markdown("Серия штатных Generate в txt2img. Сначала настройте пресет, "
                        "шаги, sampler, разрешение и Seed в обычном интерфейсе. "
                        "Один прогон = один вызов Generate (Batch count = 1). "
                        "Batch size, Hires.fix и остальные параметры сохраняются. "
                        "Обычная кнопка Stop останавливает серию.")
            with gr.Row():
                enabled = gr.Checkbox(value=False, label="Включить Benchmark")
                runs = gr.Slider(1, 100, value=5, step=1, label="Количество прогонов")
            with gr.Row():
                model = gr.Dropdown(choices=models(), value=bench.CURRENT, label="Checkpoint")
                refresh = gr.Button("Обновить списки", size="sm")
            use_modules = gr.Checkbox(value=False, label="Выбрать VAE / Text Encoder для теста")
            modules = gr.Dropdown(choices=bench.modules_list(), value=[], multiselect=True,
                                  label="VAE / Text Encoder (иначе текущие из Forge)")
            with gr.Row():
                mode = gr.Dropdown(choices=list(bench.MODES), value=bench.MODES[0], label="Режим LoRA")
                weight = gr.Slider(-2, 2, value=1, step=0.05, label="Вес выбранных LoRA")
            loras = gr.Dropdown(choices=bench.lora_list(), value=[], multiselect=True, label="LoRA")
            alt = gr.Textbox(value="", lines=2, label="Чередовать с другим промптом (необязательно)")
            gr.Markdown("Если выбрана другая модель, укажите её VAE/TE либо заранее выберите "
                        "соответствующий пресет сверху. Режим памяти меняется только обычной настройкой "
                        "AIMDO с полным перезапуском. Для сравнения задайте фиксированный seed. "
                        "Отчёты: extensions/Forge-Dynamic-VRAM/benchmark-results. "
                        "В галерее — последний прогон; обычное сохранение Forge не отключается. "
                        "Для обновления реестра моделей/LoRA используйте штатное обновление Forge, "
                        "затем нажмите «Обновить списки».")
            report_button = gr.Button("Показать последний отчёт", size="sm")
            report_view = gr.Textbox(label="Результаты", lines=8, interactive=False)
            def latest():
                files = list(bench.REPORT_ROOT.glob("*/summary.json"))
                if not files:
                    return "Отчётов пока нет."
                path = max(files, key=lambda p: p.stat().st_mtime)
                import json
                data = json.loads(path.read_text(encoding="utf-8"))
                lines = [str(path.parent),
                         f"Статус: {data['status']} | {data['engine']} | {data['completed']}/{data['requested_runs']}",
                         f"Модель: {data.get('actual_checkpoint', data.get('requested_model'))}",
                         f"Первый: {data.get('first_seconds')} s | Медиана повторов: {data.get('repeat_median_seconds')} s"]
                for r in data["runs"]:
                    lines.append(f"{r['run']}: {r['status']} | {r['seconds']} s | RAM min {r.get('ram_available_min_mib')} MiB | VRAM peak {r.get('vram_system_used_peak_mib')} MiB")
                if data.get("error"):
                    lines.append(data["error"])
                return "\n".join(lines)
            report_button.click(latest, inputs=[], outputs=[report_view], queue=False)
            def update(m, ms, ls):
                mc = models()
                valid_m = {v for _, v in mc}
                mods = bench.modules_list()
                lora_choices = bench.lora_list()
                return (gr.update(choices=mc, value=m if m in valid_m else bench.CURRENT),
                        gr.update(choices=mods, value=[v for v in ms or [] if v in mods]),
                        gr.update(choices=lora_choices, value=[v for v in ls or [] if v in lora_choices]))
            refresh.click(update, inputs=[model, modules, loras], outputs=[model, modules, loras], queue=False)
        return [enabled, model, use_modules, modules, mode, loras, weight, runs, alt]

    def process(self, p, enabled=False, *args):
        # If an incompatible Forge version or an API request bypasses the native
        # wrapper, never silently interpret Benchmark as a single generation.
        if enabled:
            raise RuntimeError("FDV Benchmark requires the native Forge txt2img Generate entry point. "
                               "Check console for integration errors; do not use via API.")


def app_started(demo, app):
    try:
        bench.install()
    except Exception as exc:
        print(f"[FDV Benchmark] Integration unavailable: {type(exc).__name__}: {exc}")


script_callbacks.on_app_started(app_started)
