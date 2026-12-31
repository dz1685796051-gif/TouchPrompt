#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
desk=${TP_DESKTOP:-"$HOME/桌面"}
py=${GEOMETRY_PYTHON:-/usr/bin/python3}
vp=${VISION_PYTHON:-"$desk/VT3Dbody/TouchPrompt_Phase3A/runtime/bin/python"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl
"$py" -B "$root/scripts/bootstrap06.py"
"$vp" -B "$root/scripts/prompt06.py" --first 130 --last 149
"$py" -B "$root/scripts/workspace06.py"
"$py" -B "$root/scripts/decompose06.py"
"$py" -B "$root/scripts/aggregate06.py"
"$py" -B "$root/scripts/figures06.py"
"$py" -B "$root/scripts/report06.py" "$root" --local
