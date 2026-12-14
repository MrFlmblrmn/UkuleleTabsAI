# 🎸 Ukulele Tab AI

[![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.65-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-brightgreen.svg)](#тесты)

Локальное веб-приложение на Python: загружаете инструментальный **MP3/WAV**,
получаете **ASCII-табулатуру для укулеле GCEA (High-G)**, слышите, как она звучит,
и сравниваете с оригиналом. Аудио никуда не отправляется — распознавание, подбор
аппликатуры и синтез выполняются на вашем компьютере.

![Результат распознавания: табулатура, плеер и экспорт](docs/screenshot.png)

## Возможности

- **Streamlit-интерфейс**: загрузка файла, настройки, табулатура, плееры, скачивание.
- **basic-pitch (Spotify)** — нейросетевая транскрибация аудио в MIDI-ноты.
- **Demucs** — опциональное разделение на дорожки (вокал / инструментал / ударные / бас)
  с **CUDA**, если доступна NVIDIA GPU. Результат кэшируется.
- **Умная аппликатура**: открытые струны, низкие лады, плавные переходы, без скачков
  «1 → 12 лад», не более одной ноты на струну.
- **Автосдвиг октав** в диапазон укулеле C4–C6 (MIDI 60–84).
- **Классическая ASCII-табулатура** с тактами и ритмической сеткой (1/8, 1/16, 1/32).
- **Синтез Карплуса-Стронга**: щипок нейлоновой струны, стерео, задержка боя.
  Fluidsynth и SoundFont не нужны.
- **Регулятор темпа** 40–220 BPM: меняет сетку и скорость воспроизведения без
  повторного распознавания.
- Экспорт **`.txt`**, **`.mid`** и **`.wav`**, а также CLI для пакетной обработки.

## Быстрый старт

### Linux

Нужен **Python 3.10** и ~6–8 ГБ свободного места.

```bash
./install.sh          # CUDA 12.4
# или: ./install.sh --cpu

./run.sh
```

Откройте <http://localhost:8501>, нажмите **«Демо»** → **«Распознать ноты»**.

### Windows 10/11

1. Установите **Python 3.10 (64-bit)** с [python.org](https://www.python.org/downloads/)
   и включите **«Add python.exe to PATH»**.
2. Скопируйте проект (без `.venv` и `.cache` из Linux).
3. В командной строке:

```bat
cd /d C:\UkuleleTabsAI
install.bat
run.bat
```

- `install.bat --cpu` — без GPU.
- Для CUDA достаточно свежего драйвера NVIDIA (`nvidia-smi`); CUDA Toolkit не нужен.
- На Windows basic-pitch автоматически использует **ONNX Runtime** — настраивать
  ничего не нужно.
- `ffmpeg` обычно не требуется: MP3/WAV читаются через libsndfile. Для редких
  форматов: `winget install Gyan.FFmpeg`.

### Ручная установка

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt      # CUDA 12.4
# или: uv pip install -r requirements-cpu.txt
python scripts/make_demo.py             # демо для кнопки «Демо»
```

> ⚠️ Используйте именно **Python 3.10**: basic-pitch и `tflite-runtime` не
> поддерживают 3.11+. NumPy зафиксирован на **1.26.4** — `tflite-runtime` собран
> под NumPy 1.x.

## Использование

1. Загрузите аудио или нажмите **«Демо»**.
2. При необходимости включите Demucs и поправьте пороги.
3. Нажмите **«Распознать ноты»**.
4. Меняйте темп и сетку, слушайте синтез, скачивайте `.txt`, `.mid`, `.wav`.

### CLI

```bash
# без Demucs, темп определится автоматически
.venv/bin/python cli.py song.mp3 --out-dir out

# с разделением дорожек на GPU
.venv/bin/python cli.py song.wav --demucs --device cuda --bpm 92

# только вокал, сетка 1/8, до 2 нот в аккорде
.venv/bin/python cli.py song.mp3 --demucs --stem vocals --grid 2 --max-notes 2
```

Результат: `out/song_ukulele_tab.txt`, `.mid` и `_preview.wav`.

На Windows используйте `cli.bat` с теми же аргументами. Полный список опций —
в [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Как это работает

```
MP3/WAV ──► [Demucs] ──► basic-pitch ──► фильтрация ──► подбор ладов ──► ASCII-таб
                                                              │
                                                              └──► Karplus–Strong ──► WAV
```

Кратко: аудио распознаётся basic-pitch, ноты фильтруются по диапазону укулеле,
затем лучевой поиск подбирает струны и лады с учётом открытых струн, растяжения
кисти и плавности переходов. Результат квантуется по сетке и синтезируется
алгоритмом Карплуса-Стронга.

Подробности: [docs/ALGORITHM.md](docs/ALGORITHM.md). Настройки интерфейса и CLI:
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Тесты

```bash
uv pip install -r requirements-dev.txt        # или ./install.sh --dev
.venv/bin/python -m pytest -q                 # ~6 с
.venv/bin/python -m pytest -q -m "not slow"   # только быстрые
RUN_DEMUCS_TESTS=1 .venv/bin/python -m pytest -q -m gpu   # Demucs на GPU
```

На Windows: `.venv\Scripts\python.exe -m pytest -q`.

Проверяются диапазон и сдвиг октав, позиции на грифе, отсутствие двух нот на
струне, структура ASCII, плавность аппликатуры, синтез WAV/MIDI, темп, полный
пайплайн на демо и рендер Streamlit-приложения.

## Производительность

Ориентировочно, на демо 20 секунд:

- basic-pitch: **~4 с** на CPU (первый запуск дольше — загрузка модели);
- Demucs `htdemucs`: **~5 с** на NVIDIA GPU, на CPU — в разы медленнее;
- маппинг + синтез: **< 1 с**.

Повторное распознавание в том же процессе занимает ~0.7 с благодаря кэшу модели.

## Ограничения

- basic-pitch ошибается на плотном миксе, реверберации и ударных.
- Инструмент не разделяет несколько гитар и не понимает штрихи (бенды, слайды,
  глушение) — табулатура отражает только высоту и ритм.
- Аппликатура подбирается эвристически, без модели руки и баррэ.

## Возможные проблемы

Частые ошибки и решения — в [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
Самые частые:

- `No module named 'pkg_resources'` → `uv pip install "setuptools<81"`.
- `_ARRAY_API not found` → в окружении NumPy 2.x, нужен `numpy==1.26.4`.

## Структура проекта

```
UkuleleTabsAI/
├── app.py                    # Streamlit-интерфейс
├── cli.py                    # headless-режим
├── modules/
│   ├── models.py             # NoteEvent / TabNote / Transcript / TabResult
│   ├── transcriber.py        # Demucs + basic-pitch + pyin + фильтрация
│   ├── ukulele_mapper.py     # октавы, аппликатуры, beam search, ASCII
│   └── synth.py              # Karplus–Strong, WAV, MIDI
├── scripts/make_demo.py      # генератор демо-аудио
├── assets/demo_ukulele.wav   # демо
├── tests/                    # unit + интеграционные тесты
├── docs/                     # алгоритм, настройки, troubleshooting, лицензии
├── requirements*.txt
├── install.sh / run.sh       # Linux
├── install.bat / run.bat     # Windows
├── cli.bat                   # CLI для Windows
└── .streamlit/config.toml
```

## Лицензия

Проект распространяется по лицензии **MIT** — см. [LICENSE](LICENSE).

Сторонние библиотеки и модели (basic-pitch, Demucs, Streamlit, PyTorch и др.)
имеют собственные лицензии: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
