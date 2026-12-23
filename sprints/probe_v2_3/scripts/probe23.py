from residual23 import *

def cases(groups,sets):
    X=[];Y=[];labels=[]
    for i in groups:
        d=load(i,'data');
        for k in range(8):
            tag=f'p{k}_';x=d[tag+'obs'][:,:2,:sets];j=d[tag+'j'];rot=d[tag+'ori'];y=np.c_[d[tag+'angle'][:,6:],(j[:,END[k//4]]-j[:,1:2]).reshape(2,-1),rot[:,:,:,:2].swapaxes(-1,-2).reshape(2,-1)].astype('f')
            for st in (0,1):
                for pol in (0,1):
                    for cs in range(sets):X.append(x[st,pol,cs]);Y.append(y[st]);labels.append((i,k,st,pol,cs))
    return np.stack(X),np.stack(Y),np.array(labels)
def feature(kind,x):
    if kind=='command':
        v=x.clone();v[...,7:9]=0;return tokens(v)
    if kind=='count':
        y=torch.zeros_like(tokens(x));y[...,0]=x[...,8]*x[...,9];y[...,1]=x[...,9];return y
    return tokens(x)
def err(pred,gt):
    def ortho(d):
        a,b=d[:,8:].reshape(-1,2,2,3).unbind(-2);e=F.normalize(a,dim=-1);j=F.normalize(b-(b*e).sum(-1,keepdim=True)*e,dim=-1);return torch.stack([e,j,torch.cross(e,j,dim=-1)],-1)
    rel=ortho(pred).transpose(-1,-2)@ortho(gt);ori=((rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1).acos().mean(-1)*180/np.pi;return A(torch.stack([(pred[:,:2]-gt[:,:2]).abs().mean(1)*180/np.pi,(pred[:,2:8]-gt[:,2:8]).reshape(-1,2,3).norm(dim=-1).mean(1)*1000,ori],1))

def main():
    x,y,l=cases(TRAIN,12);xx,yy,ll=cases(VAL,3);fam=l[:,1]//4;ff=T(ll[:,1]//4);lookup={tuple(r):idx for idx,r in enumerate(ll)};swap=[lookup[i,k,1-st,p,c] for i,k,st,p,c in ll];shuffle=[]
    for i,k,st,p,c in ll:
        donors=[v for v in VAL if v!=i];shuffle.append(lookup[donors[(i+7)%19],k,(i+3*k+7*c+p+st)%2,p,c])
    mean=T(np.stack([y[fam==f].mean(0) for f in (0,1)]));sd=T(np.stack([y[fam==f].std(0).clip(.05,None) for f in (0,1)]));xt=T(x);yt=T(y);ft=T(fam);target=T(yy);records=[]
    for kind in ('train_mean','count','command','probe_only'):
        torch.manual_seed(7201);rng=np.random.default_rng(7201);model=Pool(11,20).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001);ids=torch.arange(10,device='cuda')
        if kind!='train_mean':
            for step in range(2200):
                ix=rng.integers(len(x),size=192);b=xt[ix].clone();n=T(rng.choice(BUD,size=192));b[:,:,9]*=(ids[None,:]<n[:,None]);f=ft[ix];pred=model(feature(kind,b),b,f);loss=F.smooth_l1_loss(pred,(yt[ix]-mean[f])/sd[f],beta=.5);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for n in BUD:
                xval=T(xx).clone();xval[:,n:,9]=0;pr=mean[ff] if kind=='train_mean' else model(feature(kind,xval),xval,ff)*sd[ff]+mean[ff];errors=np.stack([err(pr[idx],target) for idx in (np.arange(len(xx)),swap,shuffle)],1)
                for f in (0,1):
                    for prot in ('both','A1','A2'):
                        mask=(ll[:,1]//4==f)&(True if prot=='both' else (ll[:,1]%4//2==(0 if prot=='A1' else 1)));v=byid(ll,errors,mask)
                        for h,metric in enumerate(['distal_deg','endpoint_mm','upstream_deg']):
                            row=dict(model=kind,family=FAM[f],protocol=prot,budget=n,metric=metric,identities=len(v));
                            for j,mode in enumerate(('correct','swapped','shuffled')):row[mode]=v[:,j,h].mean()
                            for j,mode in [(1,'swapped'),(2,'shuffled')]:row['adv_'+mode],row[mode+'_lo95'],row[mode+'_hi95']=cint(v[:,j,h]-v[:,0,h])
                            records.append(row)
        print('learnability',kind,flush=True)
    put(OUT/'probe_learnability.csv',records)
if __name__=='__main__':main()
