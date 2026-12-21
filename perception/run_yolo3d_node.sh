#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash

YOLO_VENV="${YOLO_VENV:-$HOME/yolo_venv}"
VENV_SITE=$(ls -d "${YOLO_VENV}"/lib/python*/site-packages 2>/dev/null | head -n 1 || true)
if [ -n "${VENV_SITE}" ]; then
  export PYTHONPATH="${VENV_SITE}:${PYTHONPATH:-}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/realsense_yolo_3d_node.py" "$@"
