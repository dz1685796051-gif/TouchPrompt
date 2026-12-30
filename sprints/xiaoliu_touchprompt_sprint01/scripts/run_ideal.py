"""Launch ideal.py with the same local dependency overlays used for the frozen study."""
import os,sys,runpy
from pathlib import Path
if '--workspace' not in sys.argv:raise SystemExit('run_ideal.py --workspace WORKSPACE --out SPRINT_DIRECTORY --split development|independent')
w=Path(sys.argv[sys.argv.index('--workspace')+1]).resolve()
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ.setdefault(name,'1')
for rel in ('02_anatomy/phys4d_anatomy','FAST 3DB/phys4d_fast3db'):sys.path.append(str(w/rel/'lib/python3.10/site-packages'))
script=Path(__file__).resolve().with_name('ideal.py');sys.path.insert(0,str(script.parent));sys.argv[0]=str(script);runpy.run_path(str(script),run_name='__main__')
