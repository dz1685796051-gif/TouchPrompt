"""Export fixed-case replay scene; its human mesh is visual only. BVH, not MJCF convex hull, was the scoring surface."""
import argparse,json,shutil,xml.etree.ElementTree as E
from pathlib import Path
import numpy as np
import mujoco as mj
from metric import tx

def main(o,robot):
    root=o/'local_evidence';d=root/'M130';sc=root/'M130_scene';sc.mkdir(exist_ok=True);z=np.load(d/'metric.npz');T=np.load(root/'workspace.npz')['T_base_from_optical'];Q=np.load(root/'workspace.npz');arm=Q['arm_qposadr'];base=mj.MjModel.from_xml_path(str(robot));
    for st in (0,1):
        xml=E.parse(robot);top=xml.getroot();asset=top.find('asset');world=top.find('worldbody');
        for e in top.iter():
            if 'file' not in e.attrib:continue
            name=e.attrib['file'];p=(robot.parent/name).resolve();assert p.is_relative_to(robot.parent.resolve()) and p.suffix.lower()=='.stl' and p.is_file();f=sc/name;f.parent.mkdir(parents=True,exist_ok=True)
            if not f.exists():shutil.copyfile(p,f)
        name=f'M130_state{st}.obj';surf=tx(T,z['truth'][st]);F=z['faces'];
        with (sc/name).open('w') as f:
            np.savetxt(f,surf,fmt='v %.8f %.8f %.8f');np.savetxt(f,F+1,fmt='f %d %d %d')
        E.SubElement(asset,'mesh',name='dev_body_visual',file=name);E.SubElement(world,'geom',name='dev_body_visual_only',type='mesh',mesh='dev_body_visual',contype='0',conaffinity='0',group='2',rgba='.55 .65 .7 .55');file=sc/f'replay_state{st}.xml';xml.write(file,encoding='utf-8',xml_declaration=True);m=mj.MjModel.from_xml_path(str(file));assert m.nq==base.nq;v=m.geom('dev_body_visual_only').id;assert m.geom_contype[v]==m.geom_conaffinity[v]==0;g=m.geom('col_LINK_F0_R2').id;r=np.load(d/f'reach_state{st}.npz');q=mj.MjData(m);maxerr=0
        for qarm,tip in zip(r['q_arm'],r['probe_base']):
            q.qpos[:]=m.qpos0;q.qpos[arm]=qarm;mj.mj_forward(m,q);maxerr=max(maxerr,np.linalg.norm(q.geom_xpos[g]-tip))
        assert maxerr<1e-6;print(file.name,'replay qpos->tip max m',maxerr)
    (sc/'scene_contract.json').write_text(json.dumps({'case':'M130, both archived poses','artificial_T_base_from_optical':T.tolist(),'root':'robot base (model world at home)','units':'metres','camera':'synthetic optical coordinates recovered from inverse placement; not hand-eye calibration','collision':'visual-only human mesh in exported MJCF. Exact original triangles checked by separate finite-capsule BVH in robot.py. No soft tissue or dynamics.','states':'read q_arm/offsets in sibling M130/reach_state*.npz; inject at indices workspace.arm_qposadr, others at home'},indent=2))
if __name__=='__main__':p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('robot',type=Path);a=p.parse_args();main(a.out,a.robot)
