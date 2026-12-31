#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
desk=${TP_DESKTOP:-"$HOME/桌面"}
py=${GEOMETRY_PYTHON:-/usr/bin/python3}
vp=${VISION_PYTHON:-"$desk/VT3Dbody/TouchPrompt_Phase3A/runtime/bin/python"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl
"$py" -B "$root/scripts/measure05.py"
"$vp" -B "$root/scripts/ideal05.py" --first 130 --last 149
"$vp" -B "$root/scripts/controls05.py"
"$py" -B "$root/scripts/aggregate05.py"
"$py" -B "$root/scripts/ik_check05.py"
"$py" -B "$root/scripts/robot05.py"
"$py" -B "$root/scripts/per_vertex05.py"
"$py" -B "$root/scripts/figures05.py"
"$py" -B "$root/scripts/report05.py" "$root" --local
