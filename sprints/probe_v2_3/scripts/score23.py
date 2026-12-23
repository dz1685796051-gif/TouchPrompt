from residual23 import *

def one(kind,seed,bench,rig):
    file=TMP/f'score_{bench}_{kind}_{seed}.npz'
    if file.exists():return
    model=None
    if kind.startswith(('M','K')):
        if 'step' in kind:model=Chain(kind[:2]).cuda().eval();model.load_state_dict(torch.load(WEIGHTS/f'{kind}.pt',weights_only=True))
        elif kind.endswith('long'):model=Chain(kind[:2]).cuda().eval();model.load_state_dict(torch.load(WEIGHTS/f'{kind}_{seed}.pt',weights_only=True))
        else:model=oldnet(kind,seed)
    elif kind in ('R1','R2','R3','R4'):model=Residual(kind).cuda().eval();model.load_state_dict(torch.load(WEIGHTS/f'{kind}_{seed}.pt',weights_only=True))
    labels=[];values=[];angles=[];near=[];valid=[];gtangles=[]
    for i in VAL:
        r=load(i,'rgb');z=dict(np.load(TMP/f'grid_{bench}_{i}.npz'));pp=dict(np.load(TMP/f'prior_{i}.npz'));l=z['label'];X=z['x'];G=z[str(seed)];p0=T(r['p']);s=T(r['s']);t=T(r['t0']);q0=T(r['q']);v0=T(r['v']);seen=T(z['seen']);_,j0,_=rig(s[None],p0[None],t[None]);j0=j0[0];
        for k in range(8):
            take=l[:,1]==k;lab=l[take];x=T(X[take]);g=T(G[take]);f=k//4;ff=torch.full((len(x),),f,device='cuda',dtype=torch.long);p=p0.expand(len(x),-1);priorpose=T(pp[f'{seed}_{f}_p']).expand_as(p);tag=f'p{k}_';hid=z[tag+'h'];h=T(hid);gv=T(z[tag+'v']);gj=T(z[tag+'j']);ori=T(z[tag+'ori']);ga=T(z[tag+'angle']);ms=T(np.repeat(np.unpackbits(z[f'mask_{k}'],axis=1,count=len(hid)),4,axis=0).astype(bool));st=T(lab[:,2].astype('int64'))
            if kind=='R5':
                cleaned=A(x).copy();cleaned[cleaned[...,9]==0]=0;_,ix,inv=np.unique(cleaned.reshape(len(x),-1),axis=0,return_index=True,return_inverse=True);uniq=[]
                for off in range(0,len(ix),24):uniq.append(opt5(rig,r,priorpose[0],f,x[ix[off:off+24]]))
                pr=torch.cat(uniq)[inv]
            else:
                with torch.inference_mode():
                    if kind=='RGB':pr=p
                    elif kind=='R0':pr=priorpose
                    elif kind=='M2':pr=model(q0.expand(len(x),-1),x,ff,p)
                    elif kind.startswith('K'):pr=model(q0.expand(len(x),-1),x,ff,p,rig)[0]
                    else:pr=model(x,g,ff,priorpose,rig)
            if kind in ('R0','R1','R2','R3','R4','R5'):assert torch.equal(pr[~x[...,9].bool().any(1)],priorpose[~x[...,9].bool().any(1)])
            with torch.inference_mode():
                unique,inv=torch.unique(pr,dim=0,return_inverse=True);vlist=[];jlist=[];olist=[]
                for off in range(0,len(unique),24):
                    par=unique[off:off+24];B=len(par);v,j,q=rig(s.expand(B,-1),par,t.expand(B,-1));rgb=(par==p0).all(1);vlist.append(torch.where(rgb[:,None,None],v0,v));jlist.append(torch.where(rgb[:,None,None],j0,j));olist.append(rig.orient(q,ff[:B]));
                V=torch.cat(vlist);J=torch.cat(jlist);O=torch.cat(olist);vv0=((v0[seen]-j0[1])-(gv[:,seen]-gj[:,1:2])).norm(dim=-1).mean(1)*1000
                for off in range(0,len(x),24):
                    ix=inv[off:off+24];ss=st[off:off+24];v=V[ix];j=J[ix];o=O[ix];tg=gv[ss];tj=gj[ss];par=pr[off:off+24];mask=ms[off:off+24];rel=j[:,1:2];gtroot=tj[:,1:2];e=((v[:,h]-rel)-(tg[:,h]-gtroot)).norm(dim=-1)*1000;me=lambda v:v.norm(dim=-1).mean(1)*1000;rr=o.transpose(-1,-2)@ori[ss];deg=((rr.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1).acos().mean(1)*180/np.pi;assert mask.any(1).all();metrics=torch.stack([e.mean(1),(e*mask).sum(1)/mask.sum(1),me((j[:,END[f]]-rel)-(tj[:,END[f]]-gtroot)),deg,me(v[:,h]-tg[:,h]),me((v[:,seen]-rel)-(tg[:,seen]-gtroot))-vv0[ss],(par[:,IDX[f][-2:]]-ga[ss,6:]).abs().mean(1)*180/np.pi],1);values.extend(A(metrics));
                near.extend(np.repeat(lab[:,7:8],1,axis=1));labels.extend(lab);valid.extend(A(x[:,:,9].sum(1)));angles.extend(A(pr[:,IDX[f]]));gtangles.extend(A(ga[st]));
    np.savez_compressed(file,label=np.array(labels),metric=np.array(values),angle=np.array(angles),valid=np.array(valid),gt=np.array(gtangles));print('scored',kind,seed,bench,len(labels),flush=True)

if __name__=='__main__':
    rg=Rig();stage=sys.argv[1]
    if stage=='cross':jobs=[(m,s,b) for s in SEEDS for m in ('M2','K2','K3') for b in ('old','new')]
    elif stage=='conv':jobs=[(m+'_step'+str(n),7201,'new') for m in ('K2','K3') for n in (300,1000,3000,6000)]
    elif stage=='controls':jobs=[(m,7201,'new') for m in ('R0','RGB','K1','R5')]
    elif stage=='pilot':jobs=[(m,7201,'new') for m in ('R1','R2','R3','R4')]
    else:jobs=[(m,s,'new') for s in SEEDS[1:] for m in ['R0','R5']+replication_methods()]
    for m,s,b in jobs:one(m,s,b,rg)
