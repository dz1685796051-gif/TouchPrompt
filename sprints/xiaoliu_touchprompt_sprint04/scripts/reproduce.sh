#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
desk=${TP_DESKTOP:-"$HOME/桌面"}
py=${GEOMETRY_PYTHON:-/usr/bin/python3}
vp=${VISION_PYTHON:-"$desk/VT3Dbody/TouchPrompt_Phase3A/runtime/bin/python"}
src=${OMPL_SOURCE:-"$desk/小六_感知与控制/控制-原始快照/robot_control/ros2_packages/third_party/ompl"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl
"$py" -B "$root/scripts/contact04.py"
"$py" -B "$root/scripts/fixed04.py"
"$py" -B "$root/scripts/validate04.py"
"$py" -B "$root/scripts/human04.py"
cmake -S "$root/scripts/ompl" -B "$root/local_evidence/ompl_build" -DOMPL_SOURCE="$src" -DCMAKE_CXX_FLAGS=-O0
cmake --build "$root/local_evidence/ompl_build" --target fixture_rrt -j 6
"$py" -B "$root/scripts/planner04.py"
"$vp" -B "$root/scripts/vision04.py"
"$vp" -B "$root/scripts/pool04.py"
"$py" -B "$root/scripts/probe04.py"
"$py" -B "$root/scripts/audit04.py"
"$py" -B "$root/scripts/extra_checks.py"
"$py" -B "$root/scripts/summarize04.py"
"$py" -B "$root/scripts/figures04.py"
"$py" -B "$root/scripts/report04.py"
