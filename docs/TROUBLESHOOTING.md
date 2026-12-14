# Возможные проблемы

## `ModuleNotFoundError: No module named 'pkg_resources'`

Поставьте `setuptools<81`:

```bash
uv pip install "setuptools<81"
```

## `_ARRAY_API not found` / basic-pitch не загружает `.tflite`

В окружении NumPy 2.x. Поставьте `numpy==1.26.4` — он зафиксирован в
`requirements-base.txt`:

```bash
uv pip install "numpy==1.26.4"
```

## Demucs: `Weights only load failed`

Транскрибер уже оборачивает `torch.load` для совместимости с torch 2.6.
Если используете другую версию torch, обновите/откатите PyTorch.

## CUDA out of memory

Уменьшите длину трека, закройте другие GPU-приложения. При нехватке памяти
Demucs автоматически повторит попытку на CPU.

## MP3 не читается

libsndfile 1.2+ поддерживает MP3. Для M4A/AAC нужен `ffmpeg` в системе — в
интерфейсе этот формат намеренно не включён.

- Linux: `sudo apt install ffmpeg`
- Windows: `winget install Gyan.FFmpeg`, затем перезапустить терминал.

## Долгий первый запуск

basic-pitch и Demucs скачивают модели при первом использовании. Дальше работает
кэш в `.cache/`.

## Windows: `py -3.10` не найден

Проверьте `python --version` — это должен быть Python 3.10 (64-bit). При установке
с python.org включите **«Add python.exe to PATH»**.

## Windows: ошибка при установке `tflite-runtime`

На Windows этот пакет не нужен: basic-pitch автоматически ставит `onnxruntime`.
Если вы ставили зависимости вручную, не указывайте `tflite-runtime` вручную.

## Streamlit открывается, но кнопка «Распознать» не реагирует

Проверьте, что выбран аудиофайл (или нажата кнопка «Демо»), и посмотрите вывод
терминала, из которого запущен `run.sh` / `run.bat`.
