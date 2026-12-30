import argparse,csv,hashlib,io,json,shutil,zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree
import numpy as np

R=Path(__file__).resolve().parents[1];E=R/'local_evidence';NAME='Xiaoliu_TouchPrompt_Sprint03_Evidence.zip'

def digest(stream):
    h=hashlib.sha256()
    for buf in iter(lambda: stream.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()

def file_hash(p):
    with p.open('rb') as f:return digest(f)

class Links(HTMLParser):
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src'):assert not v.startswith(('http','/')) and (R/v).is_file(),v

def main(work,s2,xml,public):
    assert not public.exists() and not (R/NAME).exists(), 'Do not overwrite an existing delivery'
    assert not (R/'model_results.csv').exists(); Links().feed((R/'report.html').read_text())
    resources={};source_map={}
    def put(name,src):
        assert name not in resources and '..' not in Path(name).parts
        if isinstance(src,Path):assert src.is_file(),src
        resources[name]=src
    for f in sorted(R.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('SHA256') and not f.name.endswith(('.zip','.sha256')):
            put(f.relative_to(R).as_posix(),f)
    a=s2/'local_evidence';rep=a/'reproduction_inputs'
    for name in ['attempts.csv','ik_seeds.csv','workspace.npz']:put('inputs/sprint02/local_evidence/'+name,a/name)
    for name in ['scripts/metric.py','scripts/robot.py','probing_observability.csv','frozen_protocol.json']:put('inputs/sprint02/'+name,s2/name)
    for i in range(130,134):
        for filename in ['metric.npz','planner.npz','reach_state0.npz','reach_state1.npz','trajectory_state0.npz','trajectory_state1.npz']:
            key=f'M{i}/{filename}';put('inputs/sprint02/local_evidence/'+key,a/key)
        key=f'touchprompt_v2/dataset/sprint_cache_headpanel/M{i}_rgb.npz';put('inputs/sprint02/local_evidence/reproduction_inputs/'+key,rep/key)
    key='assets/local/sam3d_dinov3/assets/mhr_model.pt';put('inputs/sprint02/local_evidence/reproduction_inputs/'+key,rep/key)
    for f in ['__init__.py','geom.cpp','geometry.py']:
        key='TouchPrompt_GitHub/touchprompt/'+f;put('inputs/workspace/'+key,work/key)
    prop=np.load(E/'training_proposals.npz');picks=prop['training_keys'];angles=prop['angles'];source_map={}
    for i in np.unique(picks[:,0]):
        key=f'touchprompt_v2_2/data/M{i:03}_data.npz';src=work/key;idx=np.where(picks[:,0]==i)[0]
        with np.load(src) as z:
            subset={f'p{k}_angle':z[f'p{k}_angle'] for k in set(picks[idx,1])}
            for n in idx:np.testing.assert_array_equal(angles[n],subset[f'p{picks[n,1]}_angle'][picks[n,2]])
        buf=io.BytesIO();np.savez_compressed(buf,**subset);put('inputs/workspace/'+key,buf.getvalue());source_map[key]={'kept_fields':list(subset),'original_sha256':file_hash(src)}
    put('inputs/robot_model/xleo.xml',xml)
    for f in sorted({m.attrib['file'] for m in ElementTree.parse(xml).findall('.//asset/mesh')}):put('inputs/robot_model/'+f,xml.parent/f)
    (E/'input_provenance.json').write_text(json.dumps(dict(baseline='5273e51d',archive=str(s2),actual_xml=str(xml),training_npz_projection='retains only the angle arrays actually used; checked against the 64 archived draws',training_sources=source_map,other_input_files={k:str(v) for k,v in resources.items() if k.startswith('inputs/') and isinstance(v,Path)}),indent=2,ensure_ascii=False));put('local_evidence/input_provenance.json',E/'input_provenance.json')
    inventory={k:file_hash(v) if isinstance(v,Path) else hashlib.sha256(v).hexdigest() for k,v in resources.items()};manifest=''.join(f'{v}  {k}\n' for k,v in sorted(inventory.items()));(R/'SHA256SUMS').write_text(manifest);put('SHA256SUMS',R/'SHA256SUMS')
    zip_path=R/NAME
    with zipfile.ZipFile(zip_path,'x',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k,v in sorted(resources.items()):
            if isinstance(v,Path):z.write(v,k)
            else:z.writestr(k,v)
    with zipfile.ZipFile(zip_path) as z:
        assert set(z.namelist())==set(resources) and len(z.namelist())==len(resources)
        assert z.read('SHA256SUMS').decode()==manifest
        for k,h in inventory.items():
            with z.open(k) as f:assert digest(f)==h,k
    sha=file_hash(zip_path);(R/(NAME+'.sha256')).write_text(sha+'  '+NAME+'\n')
    public.mkdir(parents=True);top=['report.html','decision.md','frozen_protocol.json','collision_validation.csv','oracle_robot_results.csv','hypothesis_coverage.csv','probing_observability.csv'];
    for k in top:shutil.copy2(R/k,public/k)
    for name in ['scripts','plotting_scripts','figure_assets']:
        dest=public/name;dest.mkdir();
        for f in (R/name).iterdir():
            if f.is_file() and f.suffix in ('.py','.cpp','.sh','.csv','.png'):shutil.copy2(f,dest/f.name)
    with (R/'failure_attribution.csv').open(newline='') as a,(public/'failure_attribution.csv').open('w',newline='') as b:
        rr=csv.DictReader(a);ww=csv.DictWriter(b,[k for k in rr.fieldnames if k not in {'q_last','tip_last_base_m','q_begin','q_end_exclusive','source_csv_line'}],extrasaction='ignore');ww.writeheader();ww.writerows(rr)
    shutil.copy2(E/'implementation_plan.json',public/'implementation_plan.json')
    print('ZIP entries:',len(resources),'bytes:',zip_path.stat().st_size,'all member SHA256 verified; repository mirror:',sum(p.is_file() for p in public.rglob('*')),'files')

if __name__=='__main__':
    a=argparse.ArgumentParser();[a.add_argument(k,type=Path) for k in ('workspace','sprint02','xml','public_dir')];p=a.parse_args();main(p.workspace,p.sprint02,p.xml,p.public_dir)
