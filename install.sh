#!/usr/bin/env bash
# Установка окружения строго на Python 3.10.
#   ./install.sh            # CUDA 12.4 (по умолчанию)
#   ./install.sh --cpu      # без GPU
#   ./install.sh --dev      # плюс pytest
set -euo pipefail

cd "$(dirname "$0")"

MODE="cuda"
DEV=0
for arg in "$@"; do
  case "$arg" in
    --cpu) MODE="cpu" ;;
    --dev) DEV=1 ;;
    --cuda) MODE="cuda" ;;
    *) echo "Неизвестный аргумент: $arg" >&2; exit 2 ;;
  esac
done

PYTHON_BIN="python3.10"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Ошибка: python3.10 не найден. Установите Python 3.10 (basic-pitch требует 3.10/3.11)." >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version' || {
  echo "Ошибка: нужен именно Python 3.10, найден:" >&2
  "$PYTHON_BIN" --version >&2
  exit 1
}

if [ ! -d .venv ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.10 .venv
  else
    "$PYTHON_BIN" -m venv .venv
  fi
else
  .venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version' 2>/dev/null || {
    echo "Ошибка: существующий .venv не на Python 3.10. Удалите .venv и запустите снова." >&2
    exit 1
  }
fi

if command -v uv >/dev/null 2>&1; then
  PIP=(uv pip install --python .venv/bin/python)
else
  .venv/bin/python -m pip install --upgrade pip wheel
  PIP=(.venv/bin/python -m pip install)
fi

if [ "$MODE" = "cpu" ]; then
  REQ="requirements-cpu.txt"
  echo "→ Установка CPU-зависимостей"
else
  REQ="requirements.txt"
  echo "→ Установка CUDA 12.4 зависимостей"
fi

"${PIP[@]}" -r "$REQ"
if [ "$DEV" = "1" ]; then
  "${PIP[@]}" -r requirements-dev.txt
fi

.venv/bin/python scripts/make_demo.py

echo
echo "Готово. Запуск:"
echo "  ./run.sh"
echo "  или: .venv/bin/python -m streamlit run app.py"
