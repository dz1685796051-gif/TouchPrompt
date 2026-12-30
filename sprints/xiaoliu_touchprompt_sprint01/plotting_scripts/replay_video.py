"""Write a fixed-view MP4 of recorded robot joint states. Commands are annotated, not executed paths."""
import argparse,csv,json,os
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import imageio_ffmpeg as ff
from PIL import Image,ImageDraw
import mujoco as mj
import numpy as np


def main(robot,case,out):
    z=np.load(case/'path.npz',allow_pickle=False); rows=list(csv.DictReader((case/'attempts.csv').open())); model=mj.MjModel.from_xml_path(str(robot)); data=mj.MjData(model);T=z['T_base_from_optical'];cmd=z['command_optical']; out.mkdir(exist_ok=True); video=str(out/'M130_kinematic_replay.mp4');writer=ff.write_frames(video,(640,480),fps=10,codec='libx264',output_params=['-threads','1']);writer.send(None);render=mj.Renderer(model,height=480,width=640);cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.06,-.12,.95];cam.azimuth=127;cam.elevation=-13;cam.distance=2.5; view=[]
    for i,r in enumerate(rows):
        start,end=z['offsets'][i:i+2];idx=np.linspace(start,end-1,10).astype(int)
        for k in idx:
            data.qpos[:]=z['qpos'][k];mj.mj_forward(model,data);render.update_scene(data,camera=cam);scene=render.scene;pos=T[:3,:3]@cmd[i,:3]+T[:3,3];geom=scene.geoms[scene.ngeom];mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,np.array([.014]*3),pos,np.eye(3).ravel(),np.array([1.,.3,.1,1.],np.float32));scene.ngeom+=1
            frame=Image.fromarray(render.render());draw=ImageDraw.Draw(frame);draw.rectangle((0,0,640,51),fill=(20,20,20));draw.text((12,5),f'M130 / attempt {i+1}: {r["status"]}',fill='white');draw.text((12,29),'Recorded FK | orange = commanded prepose, NOT measured contact',fill='white');writer.send(frame.tobytes());view.append(dict(frame=len(view),attempt=i+1,trajectory_index=int(k),status=r['status']))
    writer.close();render.close();assert ff.count_frames_and_secs(video)[0]==len(view);(out/'robot_replay_view.json').write_text(json.dumps(dict(fps=10,width=640,height=480,camera={'lookat':cam.lookat.tolist(),'azimuth':cam.azimuth,'elevation':cam.elevation,'distance':cam.distance},frame_to_path=view,spaces='XLeO base metres; kinematic replay, no elapsed-time claim, no physical simulation'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument('--'+k,type=Path,required=True) for k in ('robot','case','out')];main(**vars(p.parse_args()))
