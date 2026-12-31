"""Assemble the local report/redraw bundle and the derived public delivery directory."""
from base06 import *
import ast,shutil,subprocess,zipfile
from html.parser import HTMLParser
from report06 import facts,decisions,make

NAME='Xiaoliu_TouchPrompt_Sprint06_Redraw.zip'
PRIVATE={'.npz','.xml','.urdf','.obj','.stl','.so','.pt','.ckpt','.pth','.bin'}
class Links(HTMLParser):
    def __init__(self,root):super().__init__();self.root=root
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src') and not v.startswith('data:'):assert not v.startswith(('/','http')) and (self.root/v).is_file(),v

def main():
    repo=D/'TouchPrompt';pub=repo/'sprints/xiaoliu_touchprompt_sprint06'
    head=subprocess.check_output(['git','-C',str(repo),'rev-parse','--short=8','HEAD'],text=True).strip()
    assert head=='beafb8f3',head
    assert not pub.exists()
    for p in (O/'scripts').glob('*.py'):ast.parse(p.read_text(),str(p))
    F=facts();DEC=decisions(F);make(O,True,F,DEC);pub.mkdir(parents=True);make(pub,False,F,DEC)
    for name in ['frozen_protocol.json','paired_model_vs_map.csv','local_prompt_results.csv','pose_translation_decomposition.csv',
                 'measurement_contract.json','robot_workspace_feasibility.csv','sensor_calibration_protocol.md']:shutil.copy2(O/name,pub/name)
    for directory in ['figure_assets','scripts']:shutil.copytree(O/directory,pub/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    Links(O).feed((O/'report.html').read_text());Links(pub).feed((pub/'report.html').read_text())
    for p in pub.rglob('*'):
        if p.is_file():assert not p.is_symlink() and p.suffix.lower() not in PRIVATE,p
    assert not (pub/'local_evidence').exists()
    public=[p for p in pub.rglob('*') if p.is_file()]
    (pub/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(pub).as_posix()}\n' for p in sorted(public,key=lambda x:x.relative_to(pub).as_posix())))
    local=[p for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name not in ('SHA256SUMS',NAME)]
    (O/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(O).as_posix()}\n' for p in sorted(local,key=lambda x:x.relative_to(O).as_posix())))
    bundle=O/NAME
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(public,key=lambda x:x.relative_to(pub).as_posix()):z.write(p,p.relative_to(pub).as_posix())
    print('public files',len(public)+1,'local files',len(local)+1,'ZIP bytes',bundle.stat().st_size,'decisions',[d[1] for d in DEC])
if __name__=='__main__':main()
