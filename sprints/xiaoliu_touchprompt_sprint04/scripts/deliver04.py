from common04 import *
import ast,json,shutil,subprocess,tempfile,zipfile
from html.parser import HTMLParser
from report04 import make

TOP=['frozen_protocol.json','first_contact_validation.csv','robot_oracle_results.csv','visibility_ladder_results.csv','visual_error_decomposition.csv','ideal_probe_observability.csv','decision_data.json'];NAME='Xiaoliu_TouchPrompt_Sprint04_Redraw.zip'

def hashstream(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def sha(p):
    with p.open('rb') as f:return hashstream(f)
class Links(HTMLParser):
    def __init__(self,root):super().__init__();self.root=root
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src'):assert (self.root/v).is_file() and not v.startswith(('/','http')),v

def main():
    repo=DESK/'TouchPrompt';pub=repo/'sprints/xiaoliu_touchprompt_sprint04';assert not pub.exists() and not (OUT/NAME).exists();assert subprocess.check_output(['git','-C',str(repo),'rev-parse','--short=8','HEAD'],text=True).strip()=='35c67f5e';assert not (OUT/'model_results.csv').exists();S=json.loads((OUT/'decision_data.json').read_text());assert (S['A1']['pass_unique'],S['A2']['accepted'],S['A3']['verified_target_hit'],S['B_screen'])==(4,6,[3,0],['V0','V1']);
    for p in (OUT/'scripts').rglob('*.py'):ast.parse(p.read_text(),str(p))
    subprocess.run(['bash','-n',str(OUT/'scripts/reproduce.sh')],check=True)
    d=LOCAL/'render_scene';shutil.copytree(S2/'local_evidence/M130_scene',d,dirs_exist_ok=True);src=LOCAL/'redraw_runtime/touchprompt';src.mkdir(parents=True,exist_ok=True)
    for name in ['__init__.py','geometry.py','geom.cpp']:shutil.copy2(W/'TouchPrompt_GitHub/touchprompt'/name,src/name)
    inputs=[AS/'model.ckpt',AS/'assets/mhr_model.pt',XML,S3/'frozen_protocol.json',S3/'local_evidence/training_proposals.npz',S1/'representative_cases/reachable_fixture/path.npz',S2/'local_evidence/workspace.npz',W/'TouchPrompt_Phase3C/data/M000/visible/eval_only.npz']
    for i in range(130,150):inputs.extend([S2/f'local_evidence/M{i}/metric.npz',S2/f'local_evidence/M{i}/root_frames.npz',OLD/f'M{i}_rgb.npz',OLD/f'M{i}_data.npz',W/f'touchprompt_v2_2/data/M{i}_data.npz'])
    inputs.extend((S2/'local_evidence/M130').glob('reach_state*.npz'));inputs.extend([S2/'scripts/robot.py',S3/'scripts/geometry03.py',S3/'local_evidence/triangle_gap.so',S3/'local_evidence/human_range.csv',DESK/'小六_感知与控制/控制-原始快照/robot_control/ros2_packages/third_party/ompl/src/ompl/geometric/planners/rrt/src/RRTConnect.cpp']);write(LOCAL/'input_provenance.csv',[dict(source=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in inputs]);(LOCAL/'redraw_scope.json').write_text(json.dumps(dict(scope='Self-contained figure data and renderer source + local scene. Full inference/experiments still need separately licensed local weights and Sprint 01-03 inputs. No model weights, OMPL build tree or binaries in this ZIP.',redraw_command='MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 python3 -B scripts/figures04.py',ompl_eigen_compat='Vendored RRTConnect source unchanged. Built against Eigen3 with a build-tree-only SVD syntax adaptation in unrelated Constraint.cpp. Initial unavailable rows retained in local_evidence/fixture/attempts.csv; final 6 attempts in robot_oracle_results.csv.',private_images='local_evidence/figures',software='geometry: system Python/MuJoCo/SciPy/Bullet; visual: historical runtime Torch 2.5.1+cu118 with frozen local SAM and CPU MHR'),ensure_ascii=False,indent=2));make(OUT,True);Links(OUT).feed((OUT/'report.html').read_text());pub.mkdir(parents=True)
    for name in TOP:shutil.copy2(OUT/name,pub/name)
    for name in ['scripts','figure_assets']:shutil.copytree(OUT/name,pub/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(LOCAL/'oracle_plan.json',pub/'oracle_plan.json');make(pub,False);Links(pub).feed((pub/'report.html').read_text());assert not any(p.suffix.lower() in {'.npz','.xml','.obj','.stl','.so','.pt','.ckpt','.zip'} for p in pub.rglob('*') if p.is_file());assert not (pub/'local_evidence').exists()
    paths=[p for p in OUT.rglob('*') if p.is_file() and not any(x in p.parts for x in ('ompl_build','__pycache__')) and p.suffix not in ['.so','.pyc'] and p.name not in ('SHA256SUMS',NAME,NAME+'.sha256')];hashes={p.relative_to(OUT).as_posix():sha(p) for p in paths};manifest=''.join(f'{h}  {k}\n' for k,h in sorted(hashes.items()));(OUT/'SHA256SUMS').write_text(manifest);paths.append(OUT/'SHA256SUMS');bundle=OUT/NAME
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in paths:z.write(p,p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(bundle) as z:
        assert len(z.namelist())==len(paths) and z.read('SHA256SUMS').decode()==manifest
        for name,h in hashes.items():
            with z.open(name) as f:assert hashstream(f)==h,name
    (OUT/(NAME+'.sha256')).write_text(sha(bundle)+'  '+NAME+'\n');print('repo files',sum(p.is_file() for p in pub.rglob('*')),'ZIP entries',len(paths),'size',bundle.stat().st_size,'all SHA256 match')
if __name__=='__main__':main()
