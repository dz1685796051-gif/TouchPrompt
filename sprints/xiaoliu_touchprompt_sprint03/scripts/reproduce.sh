#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${WORKSPACE_INPUTS:-"$root/inputs/workspace"}
s2=${SPRINT02_INPUTS:-"$root/inputs/sprint02"}
xml=${ROBOT_XML:-"$root/inputs/robot_model/xleo.xml"}
py=${GEOM_PYTHON:-python3}
torchpy=${MHR_PYTHON:?Set MHR_PYTHON to the Python environment with frozen MHR-compatible PyTorch}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$root/local_evidence"
c++ -std=c++17 -O2 -shared -fPIC -I/usr/include/bullet "$root/scripts/triangle_gap.cpp" -lBulletCollision -lLinearMath -o "$root/local_evidence/triangle_gap.so"
"$py" -B "$root/scripts/check_p2.py" "$s2/local_evidence/attempts.csv" "$root/figure_assets/p2_archived_stops.csv"
"$py" -B "$root/scripts/analytic.py"
"$py" -B -c 'import csv,sys; rows=list(csv.DictReader(open(sys.argv[1]))); assert rows and all(int(r["passed"]) for r in rows if r["scope"]=="analytic_fixture")' "$root/collision_validation.csv"
"$py" -B "$root/scripts/archive_replay.py" "$work" "$s2" "$xml"
"$torchpy" -B "$root/scripts/coverage.py" "$work" "$s2/local_evidence"
"$py" -B "$root/scripts/verify_evidence.py" "$work" "$s2"
"$py" -B "$root/scripts/finish.py" "$s2"
"$py" -B "$root/plotting_scripts/diagnosis.py"
