#!/bin/sh
set -e

OPENVINO_LIBS=$(cat /openvino_libs_path)
export LD_LIBRARY_PATH="${OPENVINO_LIBS}:${LD_LIBRARY_PATH}"

echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH}"

# Backend-only container (local Docker run or Hugging Face Docker Space).
# uvicorn runs from /app where main.py and scripts/ were copied.
exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-7860}" --workers 1 --timeout-keep-alive 120

