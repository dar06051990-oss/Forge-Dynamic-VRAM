Forge Dynamic VRAM v0.0.29-rc2

Установка:
- Через Extensions / Install from URL: https://github.com/dar06051990-oss/Forge-Dynamic-VRAM.git (для кандидата ветка release/v0.0.29-rc2), затем полностью перезапустить Forge.
- Вручную: закрыть Forge, распаковать архив непосредственно в extensions/Forge-Dynamic-VRAM, запустить Forge.

Все необходимые зависимости устанавливаются штатным install.py. comfy-aimdo 0.6.0 и отсутствующий psutil устанавливаются в Python самого Forge; uv с переходом на pip при ошибке. PyTorch, Comfy-Kitchen и safetensors устанавливает сам Forge; расширение их не заменяет. Nunchaku и bitsandbytes нужны только для соответствующих форматов и управляются отдельно. Повторно уже установленные зависимости не переустанавливаются. BAT не нужен, кроме резервного способа при --skip-install / --skip-prepare-environment. Настройки и результаты старых тестов сохраняются.

Одна галочка Settings / Forge Dynamic VRAM / Dynamic VRAM (AIMDO). Apply settings, затем обычный Generate. Менеджер переключается с выгрузкой и повторной загрузкой модели без перезапуска на поддерживаемой конфигурации. Второй галочки больше нет. В Quicksettings можно добавить forge_aimdo_experimental. AIMDO остаётся инициализированным в обоих режимах. GPU Weights per Preset отключён на весь сеанс быстрого режима, встроенный GPU Weights доступен в штатном режиме. При конфликтующих стартовых параметрах используется прежний режим с перезапуском. Не переключать во время независимой GPU-работы расширений.

Требования: совместимый Forge Neo, NVIDIA CUDA, PyTorch >= 2.8, Windows build >=22000 или поддерживаемый Linux. Не используйте --cpu и expandable segments с AIMDO. NF4 требует отдельного Forge BnB NF4 Compat; NF4 LoRA пока нет. Nunchaku INT4 сохраняет собственный менеджер квантованных слоёв. Чистая установка нового кандидата ещё требует проверки.
