import ast, json
from typing import Dict,Any,Optional
from scenes import *
import trimesh

def production_method(names,file,ns):
    for name in names:
        node=next(n for n in ast.walk(ast.parse(file.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),ns)
    return [ns[k] for k in names]

def main():
    ns=dict(np=np,Dict=Dict,Any=Any,Optional=Optional,trimesh=trimesh,BASE2CAM=np.eye(4));production_method(['compute_metrics'],P/'depth_map_align.py',ns);names=['world2cam','vertices_to_glb','sam_result_to_mesh'];methods=production_method(names,P/'demo_inference_fast_sam_final.py',ns);impl=type('ProductionDepthMath',(),dict(zip(names,methods)))(); d=OUT/'pilot';F=np.load(d/'faces.npy');impl._mesh_faces=F;rows=[]
    for path in sorted(p.parent for p in d.glob('M*/p*/o*/*/frame.json')):
        f=np.load(path/'frame.npz'); raw=f['raw'];rc=f['pred_cam_t'];dd=f['depth'];dm,_=geom(raw,F);o=dict(pred_vertices=raw-rc,pred_cam_t=rc,pred_keypoints_3d=(raw[IDS]-rc));mesh=impl.sam_result_to_mesh(o,dm,dd,base2cam=np.eye(4),cam_int=K);e=float(np.abs(np.asarray(mesh.vertices)-f['prior']).max());ds=abs(float(o['scale_alignment']['scale_factor'])-float(f['scale']));assert e<1e-5 and ds<1e-6;ev=np.load(path/'eval_only.npz');vis=ev['target_visible'];rgb=np.asarray(Image.open(path/'rgb.png'));assert digest(rgb)==json.loads((path/'frame.json').read_text())['rgb_sha'];rows.append(dict(frame='/'.join(path.parts[-4:]),max_vertex_delta_m=e,scale_delta=ds,production_scale=float(f['scale']),sim_timestamp=float(ev['sim_time_s']),visible=vis.astype(int).tolist()))
    dump(OUT/'production_depth_checks.json',dict(frames=len(rows),max_vertex_delta_m=max(r['max_vertex_delta_m'] for r in rows),scope='production depth math executed unchanged; same exact raster depth inputs; no independent TRT/YOLO parity claim',rows=rows));print(len(rows),'production depth checks passed',flush=True)
if __name__=='__main__':main()
