from base23 import *
from eval22 import compat_ori

def pack_common():
    rig=Rig();diag=[];nets={s:oldnet('K1',s) for s in SEEDS};
    for i in GROUPS:
        d=load(i,'data');r=load(i,'rgb');geometry={}
        for seed,net in nets.items():
            for f in (0,1):
                p=prior(net,rig,r,f);v,j,_=rig(T(r['s'][None]),p[None],T(r['t0'][None]));vv=A(v)[0];commands=np.stack([d[f'p{k}_obs'][0,:,:,:,:7] for k in range(f*4,f*4+4)]);ff=d['F'];flat=commands.reshape(-1,7);idx,w=ray(vv,ff,flat[:,:3],flat[:,3:6]);sel=idx>=0;travel=flat[:,6].copy();pt=(vv[ff[idx[sel]]]*w[sel,:,None]).sum(1);travel[sel]=((pt-flat[sel,:3])*flat[sel,3:6]).sum(1);sel&=(travel>=0)&(travel<flat[:,6]);travel[~sel]=flat[~sel,6];geometry[f'{seed}_{f}_p']=A(p);geometry[f'{seed}_{f}_pred']=np.stack([sel,travel],-1).reshape(*commands.shape[:-1],2).astype('f')
                if i in VAL and seed==7201:
                    for k in range(4*f,4*f+4):
                        tag=f'p{k}_';x=d[tag+'obs'];gt=d[tag+'v'];jj=d[tag+'j'];pr=geometry[f'{seed}_{f}_pred'][k%4];valid=x[...,9]>0;hits=valid&(x[...,8]>0);both=hits&(pr[None,...,0]>0);y=x[...,:3]+x[...,3:6]*x[...,7:8];near=0;nn=[]
                        for st in (0,1):
                            hh=y[st][hits[st]];dd=cKDTree(gt[st,d[tag+'hidden']]).query(hh)[0];near+=int((dd<.05).sum());nn.extend(cKDTree(vv).query(hh)[0]);
                        diag.append(dict(identity=i,family=FAM[f],pair=k,kind='untranslated_K1_geometry',hits=int(hits.sum()),valid=int(valid.sum()),true_hit_recalled=int(both.sum()),near_hidden_surface_50mm=near,measured_predicted_hit_agreement=float(((hits==(pr[None,...,0]>0))&valid).sum()/valid.sum()),common_hit_range_bias_m=float((pr[None,...,1]-x[...,7])[both].mean()) if both.any() else '',common_hit_range_abs_m=float(abs(pr[None,...,1]-x[...,7])[both].mean()) if both.any() else '',hits_gt350_to_prior_fraction=float(np.mean(np.array(nn)>.35)),gt_diagnostic_root_offset_m=float(np.linalg.norm(A(j)[0,1]-jj[:,1],axis=1).mean())))
        np.savez(TMP/f'prior_{i}.npz',**geometry)
    put(OUT/'geometry_alignment.csv',diag);print('private prior-ray caches ready',flush=True)

def grids():
    rig=Rig();base=np.load(BASE)['pose'];
    for bench in ('old','new'):
        O={};
        for i in VAL:
            d=load(i,'data',bench=='old');O[i]=[d[f'p{k}_obs'][:,:2,:3] for k in range(8)]
        for i in VAL:
            d=load(i,'data',bench=='old');r=load(i,'rgb');labels=[];xx=[];mask=[];geom={s:[] for s in SEEDS};gt={};don=[v for v in VAL if v!=i];di=don[(i+7)%len(don)];priorgeo=dict(np.load(TMP/f'prior_{i}.npz'))
            for k in range(8):
                f=k//4;tag=f'p{k}_';x0=O[i][k];h=d[tag+'hidden'];gt[tag+'h']=h;gt[tag+'v']=d[tag+'v'];gt[tag+'j']=d[tag+'j'];gt[tag+'ori'],gt[tag+'angle']=compat_ori(rig,d,k,base) if bench=='old' else (d[tag+'ori'],d[tag+'angle']);
                for st in (0,1):
                    for pol in (0,1):
                        for cs in range(3):
                            for n in BUD:
                                inf=int(info(x0[0,pol,cs,:n],x0[1,pol,cs,:n]));target=x0[st,pol,cs,:n];hits=(target[:,9]>.5)&(target[:,8]>.5);y=target[hits,:3]+target[hits,3:6]*target[hits,7:8];keep=cKDTree(y).query(gt[tag+'v'][st,h])[0]>.05 if len(y) else np.ones(len(h),bool);mask.append(np.packbits(keep));ds=(i+3*k+7*cs+pol+st)%2
                                for mode,x in enumerate((x0[st,pol,cs],x0[1-st,pol,cs],O[di][k][ds,pol,cs],x0[st,pol,cs])):
                                    a=x.copy();a[n:,9]=0
                                    if mode==3:a[:,9]=0
                                    xx.append(a);labels.append((i,k,st,pol,cs,n,mode,inf));
                                    for seed in SEEDS:
                                        # Shuffled origins belong to donor but intersections must be against target K1 (not donor geometry).
                                        g=priorgeo[f'{seed}_{f}_pred'][k%4,pol,cs].copy() if mode!=2 else np.zeros((10,2),'f');geom[seed].append(g)
            labels=np.array(labels,np.int16);xx=np.stack(xx);extra={};
            for seed in SEEDS:
                gg=np.asarray(geom[seed]);
                for f in (0,1):
                    ids=np.where((labels[:,1]//4==f)&(labels[:,6]==2))[0];p=T(priorgeo[f'{seed}_{f}_p']);v,_,_=rig(T(r['s'][None]),p[None],T(r['t0'][None]));vv=A(v)[0];flat=xx[ids,:,:7].reshape(-1,7);idx,w=ray(vv,d['F'],flat[:,:3],flat[:,3:6]);sel=idx>=0;t=flat[:,6].copy();t[sel]=(((vv[d['F'][idx[sel]]]*w[sel,:,None]).sum(1)-flat[sel,:3])*flat[sel,3:6]).sum(1);sel&=(t>=0)&(t<flat[:,6]);t[~sel]=flat[~sel,6];gg[ids]=np.stack([sel,t],1).reshape(-1,10,2)
                extra[str(seed)]=gg
            for k in range(8):extra[f'mask_{k}']=np.stack(mask[k*48:(k+1)*48]);
            np.savez(TMP/f'grid_{bench}_{i}.npz',label=labels,x=xx,seen=d['seen'],**gt,**extra)
        print('aligned grid',bench,flush=True)
if __name__=='__main__':pack_common();grids()
