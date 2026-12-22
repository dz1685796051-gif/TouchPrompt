from paired import *

def run(name,seed,bank,rig,gate,sets=(0,1,2)):
    file=WORK/f'pred_{name}_{seed}.npz'
    if file.exists():return
    if name=='M0':net=model(seed)
    else:
        net=Net(**config(name,gate)).cuda().eval();net.load_state_dict(torch.load(NEW/f'{name}_{seed}.pt',weights_only=True))
    vals=[];labels=[];inf=[];hits=[];hcounts=[];selvis=[]
    with torch.inference_mode():
        for i in VAL:
            d,r=bank.full[i];q=tensor(r['q']);p=tensor(r['p']);t=tensor(r['t0']);s=tensor(r['s']);v0=tensor(r['v']);_,j0,_=rig(s[None],p[None],t[None]);j0=j0[0];lookup=defaultdict(list)
            for k in range(8):
                f=k//4;tag=f'p{k}_';xx=d[tag+'obs'];gtangs=d[tag+'angle'];gp=bank.out[i,k];donors=[v for v in VAL if v!=i];di=donors[(i+7)%len(donors)];other=bank.out[di,k]['obs'];x=[];states=[];ms=[]
                for pol in (0,1):
                    for cs in sets:
                        for n in (0,1,3,5,10):
                            for state in (0,1):
                                info=int(informative(xx[0,pol,cs,:n],xx[1,pol,cs,:n]));correct=xx[state,pol,cs,:n];nh=int((correct[:,8]*correct[:,9]).sum());nv=int(correct[:,9].sum());donor_state=np.random.default_rng(88114+i*1000+k*100+pol*30+cs*2+state).integers(2)
                                for mode,source in enumerate([xx[state,pol,cs],xx[1-state,pol,cs],other[donor_state,pol,cs],xx[state,pol,cs]]):
                                    a=source.copy();a[n:,9]=0
                                    if mode==3:a[:,9]=0
                                    x.append(a);states.append(state);ms.append((i,k,pol,cs,n,state,mode,info,nh,nv))
                x=tensor(np.stack(x));fg=torch.full((len(x),),f,device='cuda',dtype=torch.long);pb=p.expand(len(x),-1);qq=q.expand(len(x),-1);idx=tensor(IDX)[fg];pr=scatter(pb,idx,(pb.gather(1,idx)+net(qq,x,fg)).clamp(-.05,2.75)) if name=='M0' else net(qq,x,fg,pb);empty=~(x[...,9]>.5).any(1);pr=torch.where(empty[:,None],pb,pr);aa=arr(pr[:,IDX[f]]);# exact unique poses per identity/family reduce identical/null repeats, never approximate
                # Geometry cache key is the exact full parameter bytes, not a rounded angle.
                for b,meta in enumerate(ms):lookup[arr(pr[b]).tobytes()].append((meta,aa[b]))
            keys=list(lookup); vref={};jref={};hidx={};angles={}
            for k in range(8):
                tag=f'p{k}_';vref[k]=tensor(d[tag+'v']);jref[k]=tensor(d[tag+'j']);hidx[k]=tensor(d[tag+'hidden']);angles[k]=tensor(d[tag+'angle'])
            for off in range(0,len(keys),32):
                chunk=keys[off:off+32];pp=tensor(np.stack([np.frombuffer(key,dtype=np.float32) for key in chunk]));v,j,_=rig(s.expand(len(chunk),-1),pp,t.expand(len(chunk),-1));
                for b,key in enumerate(chunk):
                    metas=lookup[key];rgb=key==r['p'].tobytes();vb=v0 if rgb else v[b];jb=j0 if rgb else j[b];by=defaultdict(list)
                    for meta,ang in metas:by[meta[1],meta[5]].append((meta,ang))
                    for (k,st),items in by.items():
                        f=k//4;h=hidx[k];gt=vref[k][st];gj=jref[k][st];dif=(vb[h]-jb[1])-(gt[h]-gj[1]);jerr=jb[END[f]]-jb[1]-(gj[END[f]]-gj[1]);ag=tensor(items[0][1]);metrics=arr(torch.stack([dif.norm(dim=-1).mean()*1000,jerr.norm(dim=-1).mean()*1000,(ag-angles[k][st]).abs().mean()*180/np.pi]));
                        for meta,ang in items:
                            labels.append(meta[:7]);inf.append(meta[7]);hcounts.append(meta[8:]);vals.append(metrics)
                            if i==VAL[0] and k in (0,4) and meta[2:7]==(0,0,10,0,0) and seed==7201 and name in ('M0','M2','M3'):
                                selvis.append((k,arr(vb-jb[1]),arr(gt-gj[1]),arr(v0-j0[1]),d['F']))
            if i==VAL[0] and selvis:
                np.savez(WORK/f'visual_{name}.npz',**{f'{j}_{k}':v for k,vv,gg,rr,ff in selvis for j,v in [('v',vv),('gt',gg),('rgb',rr),('faces',ff)]});selvis=[]
    labels=np.asarray(labels,np.int16);vals=np.array(vals);order=np.lexsort(labels.T[::-1]);expected=20*8*2*len(sets)*5*2*4;assert len(labels)==expected; np.savez_compressed(file,label=labels[order],metrics=vals[order],info=np.asarray(inf,np.uint8)[order],counts=np.asarray(hcounts,np.uint8)[order]);print('evaluated',name,seed,expected,flush=True)

if __name__=='__main__':
    gate=json.loads((RES/'correctness_gate.json').read_text());assert gate['gt_replay_passed'];bank=PairData(VAL);rig=Rig();stage=sys.argv[1];ms=['M0','NewRec','M1','M2','M3','Hits','Count'] if stage=='pilot' else ['M0']+json.loads((RES/'shortlist.json').read_text())['replicate'];
    if stage=='fixed':ms=['M1_fixed','M2_fixed']
    if stage not in ('pilot','replicate','fixed'):raise ValueError('unknown stage')
    for seed in ([7201] if stage in ('pilot','fixed') else SEEDS[1:]):
        for m in ms:run(m,seed,bank,rig,gate)
