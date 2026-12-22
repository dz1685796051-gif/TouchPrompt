import io,json,pickle,zipfile
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from .geometry import projection

class Safe(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('numpy.core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),('numpy.core.multiarray','scalar'),('_codecs','encode')}
        if (module,name) not in allowed: raise ValueError((module,name))
        return super().find_class(module,name)

def unpack(b): return Safe(io.BytesIO(b),encoding='latin1').load()

class BarycentricSMPL:
    def __init__(self,F,assets):
        top=assets/'mhr_face_mask.ply'; mp=assets/'mhr2smpl_mapping.npz'
        header,data=top.read_bytes().split(b'end_header\n',1)
        assert all(t in header for t in (b'format binary_little_endian 1.0',b'element vertex 18439',b'element face 36874'))
        faces=np.frombuffer(data,dtype=[('count','u1'),('v','<i4',(3,))],offset=18439*16)
        assert (faces['count']==3).all() and np.array_equal(faces['v'],F)
        with np.load(mp) as z: tri=z['triangle_ids'];self.b=z['baryc_coords']
        assert tri.shape==(6890,) and tri.min()>=0 and tri.max()<len(F) and self.b.shape==(6890,3) and np.isfinite(self.b).all() and np.allclose(self.b.sum(1),1)
        self.ids=F[tri]

    def surface(self,v): return (v[self.ids]*self.b[:,:,None]).sum(1)

class NativeSMPL24(BarycentricSMPL):
    def __init__(self,F,smpl_model,assets):
        super().__init__(F,assets)
        self.reg=smpl_model.J_regressor.detach().cpu().to_dense().double().numpy()
        assert self.reg.shape==(24,6890) and np.isfinite(self.reg).all() and np.allclose(self.reg.sum(1),1,atol=1e-5)

    def gt(self,v): return self.reg @ v

    def pred(self,v): return self.gt(self.surface(v))

class ThreeDPW:
    name='3DPW'
    def __init__(self,root,smpl_dir):
        self.smpl_dir=smpl_dir
        self.paths=[root/x for x in ('sequenceFiles.zip','imageFiles.zip')];self.seq,self.images=map(zipfile.ZipFile,self.paths)
        self.models={}

    @lru_cache(maxsize=1)
    def seqdata(self,s): return unpack(self.seq.read(f'sequenceFiles/test/{s}.pkl'))

    def tracks(self):
        tracks={};inventory=[]
        for info in sorted(self.seq.namelist()):
            p=Path(info)
            if p.parent.as_posix()!='sequenceFiles/test' or p.suffix!='.pkl' or p.name.startswith('.'):continue
            s=p.stem;d=self.seqdata(s);assert str(d['sequence'])==s
            for pid,mask in enumerate(d['campose_valid']):
                assert len(mask)==len(d['cam_poses'])==len(d['poses'][pid]);valid=np.flatnonzero(mask);key=f'{s}/{pid}'
                tracks[key]=[dict(sequence=s,person=pid,frame=int(i),image=f'imageFiles/{s}/image_{i:05}.jpg') for i in valid]
                for r in tracks[key]: self.images.getinfo(r['image'])
                inventory.append(dict(track=key,total=len(mask),valid=len(valid),invalid=len(mask)-len(valid)))
        return tracks,inventory

    def frame(self,r,corr=None):
        import cv2
        import smplx
        s,p,i=r['sequence'],r['person'],r['frame'];d=self.seqdata(s);gender={'m':'male','f':'female'}[d['genders'][p]]
        if gender not in self.models: self.models[gender]=smplx.SMPL(model_path=str(self.smpl_dir/f'SMPL_{gender.upper()}.pkl'),gender=gender,num_betas=10).eval()
        m=self.models[gender];v=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32).reshape(1,-1)
        pose=d['poses'][p][i];C=np.asarray(d['cam_poses'][i]);assert d['campose_valid'][p][i] and np.allclose(C[3],[0,0,0,1]) and np.allclose(C[:3,:3]@C[:3,:3].T,np.eye(3),atol=1e-4) and np.linalg.det(C[:3,:3])>0
        with torch.no_grad():world=m(global_orient=v(pose[:3]),body_pose=v(pose[3:]),transl=v(d['trans'][p][i]),betas=v(d['betas'][p][:10])).vertices[0].numpy()
        gt=world@C[:3,:3].T+C[:3,3];K=np.asarray(d['cam_intrinsics']);assert not any('distort' in k.lower() for k in d), 'distortion coefficients need explicit handling'
        bgr=cv2.imdecode(np.frombuffer(self.images.read(r['image']),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION);assert bgr is not None
        return dict(image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),K=K,gt=gt,F=m.faces.astype('i'),smpl=m)

def read_ply(path):
    data = Path(path).read_bytes()
    header, body = data.split(b'end_header\n', 1)
    assert b'format binary_little_endian 1.0' in header
    lines = header.decode().splitlines()
    nv = int(next(t for t in lines if t.startswith('element vertex')).split()[-1])
    nf = int(next(t for t in lines if t.startswith('element face')).split()[-1])
    v = np.frombuffer(body, dtype='<f4', count=nv * 3).reshape(nv, 3).astype(float)
    f = np.frombuffer(body, dtype=[('count', 'u1'), ('v', '<i4', (3,))], count=nf, offset=nv * 12)
    assert (f['count'] == 3).all()
    return v, f['v'].astype('i')

class Prox:
    def __init__(self,root):
        import cv2
        self.cv2 = cv2
        self.root=root
        self.color = json.loads((self.root / 'calibration/Color.json').read_text())
        self.ir = json.loads((self.root / 'calibration/IR.json').read_text())
        self.K = np.asarray(self.color['camera_mtx'], float)
        self.D = np.asarray(self.color['k'], float)
        self.Kd = np.asarray(self.ir['camera_mtx'], float)
        self.Dd = np.asarray(self.ir['k'], float)
        self.Tc, self.Td = np.eye(4), np.eye(4)
        self.Tc[:3] = self.color['view_mtx']
        self.Td[:3] = self.ir['view_mtx']
        self.depth_to_rgb = self.Tc @ np.linalg.inv(self.Td)
        first = sorted((self.root / 'fittings/mosh').glob('*/meshes/*/000.ply'))[0]
        _, self.faces = read_ply(first)
        self.mapx, self.mapy = cv2.initUndistortRectifyMap(self.K, self.D, None, self.K, (1920, 1080), cv2.CV_32FC1)

    def geometry(self, row):
        v, f = read_ply(self.root / row['mesh'])
        assert v.shape == (10475, 3) and np.array_equal(f, self.faces)
        return v, None

    def frame(self, row):
            cv2 = self.cv2
            seq, frame = row['sequence'], row['frame_name']
            rec = self.root / 'recordings' / seq
            rgb = cv2.flip(cv2.imread(str(rec / 'Color' / (frame + '.jpg'))), 1)
            mask = cv2.flip(cv2.imread(str(rec / 'BodyIndexColor' / (frame + '.png')), -1), 1)
            rgb = cv2.remap(rgb, self.mapx, self.mapy, cv2.INTER_LINEAR)
            mask = cv2.remap((mask == 0).astype('uint8'), self.mapx, self.mapy, cv2.INTER_NEAREST).astype(bool)
            kp = json.loads((self.root / 'keypoints' / seq / (frame + '_keypoints.json')).read_text())['people']
            assert len(kp) == 1, 'Ambiguous observed keypoint association'
            observed = np.asarray(kp[0]['pose_keypoints_2d'], float).reshape(-1, 3)
            observed[:, :2] = cv2.undistortPoints(observed[:, :2].reshape(-1, 1, 2), self.K, self.D, P=self.K)[:, 0]
            gt, joint = self.geometry(row)
            dep = cv2.flip(cv2.imread(str(rec / 'Depth' / (frame + '.png')), -1), 1).astype(float) / 8000
            yy, xx = np.nonzero((dep > .3) & (dep < 10))
            z = dep[yy, xx]
            xy = cv2.undistortPoints(np.c_[xx, yy].astype(float).reshape(-1, 1, 2), self.Kd, self.Dd)[:, 0]
            points = np.c_[xy * z[:, None], z]
            points = points @ self.depth_to_rgb[:3, :3].T + self.depth_to_rgb[:3, 3]
            uv = projection(points, self.K)
            pix = np.rint(uv).astype(int)
            valid = (points[:, 2] > .3) & (pix >= 0).all(1) & (pix < [1920, 1080]).all(1)
            selected = np.zeros(len(points), bool)
            selected[valid] = mask[pix[valid, 1], pix[valid, 0]]
            return dict(image=rgb[:, :, ::-1].copy(), K=self.K, gt=gt, F=self.faces,
                        joints=joint, observed=observed, mask=mask, depth_points=points[selected],
                        depth_all_points=points, depth_all_uv=uv)
