from train22 import *
from scipy.spatial import cKDTree
MODES=('correct','swapped','shuffled','null');MET=['hidden_root_mm','untouched_hidden_mm','endpoint_mm','angle_MAE_deg','parent_orientation_deg','visible_degradation_mm','camera_hidden_mm'];

def geometry(rig,r,f,x):
    B=len(x);p=T(r['p']).expand(B,-1);s=T(r['s']).expand(B,-1);t=T(r['t0']).expand(B,-1);family=torch.full((B,),f,device='cuda',dtype=torch.long);hit=(x[...,8]>.5)&(x[...,9]>.5);end=x[...,:3]+x[...,3:6]*x[...,7:8];ids=torch.linspace(0,len(r['v'])-1,2048,device='cuda').long();z=torch.zeros(B,8,device='cuda',requires_grad=True);opt=torch.optim.Adam([z],lr=.09);best=p.clone();
    def surf(v):
        dist=torch.cdist(end,v).amin(-1);return ((torch.where(dist<.03,.5*dist.square()/.03,dist-.015))*hit).sum(1)/hit.sum(1).clamp_min(1)
    with torch.no_grad():base=surf(T(r['v'])[ids].expand(B,-1,-1));bestloss=base.clone()
    for step in range(12):
        pr=rig.apply(p,family,z);v,_,_=rig(s,pr,t);loss=surf(v[:,ids])+.025*(pr.gather(1,rig.idx[family])-p.gather(1,rig.idx[family])).square().mean(1);keep=(loss.detach()<bestloss)&hit.any(1);best=torch.where(keep[:,None],pr.detach(),best);bestloss=torch.minimum(bestloss,loss.detach());opt.zero_grad();loss.sum().backward();opt.step()
    return best

def predict(rig,kind,net,r,f,x):
    # Deduplicate only equivalent effective inputs. K4 only uses the set of measured valid endpoints.
    xx=x.copy();xx[xx[:,:,9]==0]=0
    if kind=='K4':xx[xx[:,:,8]==0]=0
    if kind=='K1':xx[:,:,:9]=0
    _,ix,inv=np.unique(xx.reshape(len(xx),-1),axis=0,return_index=True,return_inverse=True);out=[]
    for start in range(0,len(ix),24):
        x1=T(x[ix[start:start+24]]);B=len(x1);p=T(r['p']).expand(B,-1);ff=torch.full((B,),f,device='cuda',dtype=torch.long)
        if kind=='K4':ans=geometry(rig,r,f,x1) if (x1[:,:,8]*x1[:,:,9]).any() else p
        elif kind=='RGB':ans=p
        else:
            with torch.inference_mode():ans=net(T(r['q']).expand(B,-1),x1,ff,p,rig)[0]
        out.append(A(ans))
    return np.concatenate(out)[inv]

def compat_ori(rig,d,k,base):
    f=k//4;p=np.tile(base,(2,1));p[:,IDX[f][6:]]=d[f'p{k}_angle'];ff=T([f,f]);
    with torch.no_grad():_,_,q=rig(T(d['shape']).expand(2,-1),T(p),T(d['cam'].astype('f')).expand(2,-1));return A(T(d['rot'].astype('f'))@rig.orient(q,ff)),p[:,IDX[f]]

def run(kind,seed,rig,compat=False):
    bench='compat' if compat else 'v22';dest=WORK/f'eval_{bench}_{kind}_{seed}.npz'
    if dest.is_file():return
    sets=range(1 if compat else 3);net=None
    if kind not in ('K4','RGB'):
        net=Chain(kind).cuda().eval();net.load_state_dict(torch.load(CK/f'{kind}_{seed}.pt',weights_only=True))
    obs={}; labels=[];metrics=[];outang=[]
    with np.load(BASE) as z:base=z['pose']
    for i in VAL:
        data=load(i,'data',compat);obs[i]=[data[f'p{k}_obs'][:,:2,:len(sets)] for k in range(8)]
    for i in VAL:
        d=load(i,'data',compat);r=load(i,'rgb');v0=T(r['v']);s=T(r['s']);t=T(r['t0']);p0=T(r['p']);_,j0,_=rig(s[None],p0[None],t[None]);j0=j0[0];seen=T(d['seen']);
        for k in range(8):
            f=k//4;tag=f'p{k}_';O,angles=compat_ori(rig,d,k,base) if compat else (d[tag+'ori'],d[tag+'angle']);orient=T(O);ang=T(angles);hid=d[tag+'hidden'];h=T(hid);gv=T(d[tag+'v']);gj=T(d[tag+'j']);x0=obs[i][k];donors=[g for g in VAL if g!=i];di=donors[(i+7)%len(donors)];xother=obs[di][k];vis0=((v0[seen]-j0[1])-(gv[:,seen]-gj[:,1:2])).norm(dim=-1).mean(-1)*1000
            for st in (0,1):
                x=[];metas=[];masks=[]
                for pol in (0,1):
                    for cs in sets:
                        for n in (1,3,5,10):
                            target=x0[st,pol,cs,:n];hit=(target[:,9]>.5)&(target[:,8]>.5);y=target[hit,:3]+target[hit,3:6]*target[hit,7:8];keep=cKDTree(y).query(d[tag+'v'][st,hid])[0]>.05 if len(y) else np.ones(len(hid),bool);inf=int(info(x0[0,pol,cs,:n],x0[1,pol,cs,:n]));dstate=(i+3*k+7*cs+pol+st)%2
                            for mode,xx in enumerate([x0[st,pol,cs],x0[1-st,pol,cs],xother[dstate,pol,cs],x0[st,pol,cs]]):
                                a=xx.copy();a[n:,9]=0
                                if mode==3:a[:,9]=0
                                x.append(a);metas.append((i,k,st,pol,cs,n,mode,inf));masks.append(keep)
                x=np.stack(x);pars=predict(rig,kind,net,r,f,x);empty=~x[:,:,9].astype(bool).any(1);assert np.array_equal(pars[empty],np.broadcast_to(r['p'],pars[empty].shape));outang.extend(pars[:,IDX[f]]);labels.extend(metas)
                with torch.inference_mode():
                    for off in range(0,len(x),24):
                        pr=T(pars[off:off+24]);B=len(pr);v,j,q=rig(s.expand(B,-1),pr,t.expand(B,-1));use=(pr==p0).all(1);v=torch.where(use[:,None,None],v0,v);j=torch.where(use[:,None,None],j0,j);rot=rig.orient(q,torch.full((B,),f,device='cuda',dtype=torch.long));rel=rot.transpose(-1,-2)@orient[st];deg=((rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1).acos().mean(1)*180/np.pi;norm=lambda a:a.norm(dim=-1).mean(1)*1000;err=((v[:,h]-j[:,1:2])-(gv[st,h]-gj[st,1])).norm(dim=-1)*1000;mask=T(np.stack(masks[off:off+B]));u=(err*mask).sum(1)/mask.sum(1).clamp_min(1);u=u.masked_fill(~mask.any(1),float('nan'));metrics.extend(A(torch.stack([err.mean(1),u,norm((j[:,END[f]]-j[:,1:2])-(gj[st,END[f]]-gj[st,1])),(pr[:,IDX[f][6:]]-ang[st,6:]).abs().mean(1)*180/np.pi,deg,norm((v[:,seen]-j[:,1:2])-(gv[st,seen]-gj[st,1]))-vis0[st],norm(v[:,h]-gv[st,h])],1)))
        if i in (VAL[0],VAL[9],VAL[-1]):print('scored',bench,kind,seed,i,flush=True)
    np.savez_compressed(dest,label=np.array(labels,np.int16),metric=np.array(metrics),angle=np.array(outang));print('finished',bench,kind,seed,len(labels),flush=True)

if __name__=='__main__':
    stage=sys.argv[1];rig=Rig()
    if stage=='geom':
        for compat in (False,True):
            for kind in ('RGB','K4'):run(kind,0,rig,compat)
    else:
        kinds=['K0','K1','K2','K3'] if stage=='pilot' else json.loads((RES/'shortlist.json').read_text())['learned'];seeds=SEEDS[:1] if stage=='pilot' else SEEDS[1:]
        for seed in seeds:
            for kind in kinds:
                for compat in (False,True):run(kind,seed,rig,compat)
