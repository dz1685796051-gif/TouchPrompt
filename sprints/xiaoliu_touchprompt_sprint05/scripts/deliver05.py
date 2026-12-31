from base05 import *
import ast,shutil,subprocess,zipfile
from html.parser import HTMLParser
from report05 import make

NAME='Xiaoliu_TouchPrompt_Sprint05_Redraw.zip'
class Links(HTMLParser):
    def __init__(self,root):super().__init__();self.root=root
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src'):assert not v.startswith(('/','http')) and (self.root/v).is_file(),v
def hs(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def sha(p):
    with p.open('rb') as f:return hs(f)

def collect():
    rd=L/'redraw_inputs';rd.mkdir(exist_ok=True);sources=[]
    for lv in ['V0','V1','V2','V3']:
        for s in (0,1):
            p=E4/f'M130/{lv}_s{s}.npz';shutil.copy2(p,rd/p.name);sources.append(p)
    for p in [E4/'M130/scene.npz',E4/'M130/V1_commands.npz',E4/'figures/visibility_mesh_comparison.png',E4/'ompl_build/libfixture_rrt.so',S4/'scripts/fixed04.py',S4/'scripts/contact04.py',S4/'scripts/common04.py',S3/'scripts/geometry03.py',S4/'scripts/human04.py',S4/'scripts/planner04.py']:
        q=rd/p.name;shutil.copy2(p,q);sources.append(p)
    scene=L/'redraw_scene'
    for f in ['xleo.xml','xleo.urdf']:shutil.copy2(XML.parent/f,scene/f);sources.append(XML.parent/f)
    runtime=L/'redraw_runtime/touchprompt';runtime.mkdir(parents=True,exist_ok=True)
    for f in ['__init__.py','geometry.py','geom.cpp']:shutil.copy2(W/'TouchPrompt_GitHub/touchprompt'/f,runtime/f);sources.append(W/'TouchPrompt_GitHub/touchprompt'/f)
    write(L/'input_provenance.csv',[dict(source=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sources]);(L/'redraw_scope.json').write_text(json.dumps(dict(scope='Local-only raw RGB, meshes, XLeO MJCF/STL, joint trajectories, per-vertex errors and renderer source. No MHR/SAM weights, no SI data, no hardware I/O.',zip=NAME,public_repo='derived CSV/PNG/scripts only; XLeO viewer reads a user-authorized local directory',figures='Figure 1-5 from stored FK, real input images and actual frozen inference; no planner/concept/GT-as-deployment figures'),ensure_ascii=False,indent=2))

def main():
    repo=D/'TouchPrompt';pub=repo/'sprints/xiaoliu_touchprompt_sprint05';assert not pub.exists() and not (O/NAME).exists();assert subprocess.check_output(['git','-C',str(repo),'rev-parse','--short=8','HEAD'],text=True).strip()=='8a5cd62f';assert not (O/'model_results.csv').exists()
    for p in (O/'scripts').rglob('*.py'):ast.parse(p.read_text(),str(p))
    subprocess.run(['bash','-n',str(O/'scripts/reproduce.sh')],check=True)
    collect();make(O,True);pub.mkdir(parents=True);make(pub,False)
    for name in ['frozen_protocol.json','sensor_interface.csv','measurement_audit.csv','ideal_model_results.csv','ideal_supplement_controls.csv','robot_results.csv','robot_gates.csv']:shutil.copy2(O/name,pub/name)
    shutil.copy2(L/'supplement_protocol.json',pub/'supplement_protocol.json')
    for directory in ['figure_assets','scripts']:shutil.copytree(O/directory,pub/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    Links(O).feed((O/'report.html').read_text());Links(pub).feed((pub/'report.html').read_text())
    assert not any(p.is_symlink() or p.suffix.lower() in {'.npz','.xml','.obj','.stl','.so','.pt','.ckpt','.zip'} for p in pub.rglob('*') if p.is_file());assert not (pub/'local_evidence').exists();assert b'xm-private' not in (pub/'report.html').read_bytes()
    paths=[p for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.pyc'] and p.name not in ('SHA256SUMS',NAME,NAME+'.sha256')];hashes={p.relative_to(O).as_posix():sha(p) for p in paths};manifest=''.join(f'{h}  {k}\n' for k,h in sorted(hashes.items()));(O/'SHA256SUMS').write_text(manifest);paths.append(O/'SHA256SUMS');bundle=O/NAME
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in paths:z.write(p,p.relative_to(O).as_posix())
    with zipfile.ZipFile(bundle) as z:
        assert len(z.namelist())==len(paths) and z.read('SHA256SUMS').decode()==manifest
        for name,h in hashes.items():
            with z.open(name) as f:assert hs(f)==h,name
    (O/(NAME+'.sha256')).write_text(sha(bundle)+'  '+NAME+'\n');print('repo files',sum(p.is_file() for p in pub.rglob('*')),'ZIP entries',len(paths),'ZIP bytes',bundle.stat().st_size,'all SHA256 match')
if __name__=='__main__':main()
