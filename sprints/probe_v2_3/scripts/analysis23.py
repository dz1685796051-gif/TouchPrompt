from base23 import *

def result(m,s,bench='new'):
    with np.load(TMP/f'score_{bench}_{m}_{s}.npz') as z:b=z['label'];v=z['metric'];a=z['angle'];g=z['gt'];valid=z['valid']
    assert len(v)==30720 and np.array_equal(b[:,6],np.tile(np.arange(4),len(v)//4)) and np.array_equal(b[:,[0,1,2,3,4,5,7]],np.repeat(b[::4,[0,1,2,3,4,5,7]],4,axis=0));assert np.isfinite(v).all();return b[::4],v.reshape(-1,4,7),a.reshape(-1,4,8),g[::4],valid.reshape(-1,4)

def subset(b,f='both',proto='both',pol='both',n='all',inform='all'):
    sel=np.ones(len(b),bool)
    if f!='both':sel&=(b[:,1]//4==FAM.index(f))
    if proto!='both':sel&=(b[:,1]%4//2==int(proto=='A2'))
    if pol!='both':sel&=(b[:,3]==int(pol=='distributed'))
    if n!='all':sel&=b[:,5]==n
    if inform!='all':sel&=b[:,7]==int(inform=='distinguishable')
    return sel

def summ(b,v,a,gt,mask):
    ids=byid(b,v,mask);delta=byid(b,np.linalg.norm(a[:,0]-a[:,1],axis=-1),mask);r=dict(identities=len(ids),observations=int(mask.sum()),pose_swap_L2_rad=delta.mean());
    for j,mode in enumerate(MODES):
        r[mode+'_mm']=ids[:,j,0].mean();r['adv_'+mode+'_mm'],r['adv_'+mode+'_lo95'],r['adv_'+mode+'_hi95']=cint(ids[:,j,0]-ids[:,0,0]);
    for j,k in enumerate(METRICS):r[k],r[k+'_lo95'],r[k+'_hi95']=cint(ids[:,0,j])
    return r

def phase1():
    cross=[];conv=[];diag=[]
    for bname in ('old','new'):
        for m in ('M2','K2','K3'):
            bundle=[result(m,s,bname) for s in SEEDS];b,_,_,gt,_=bundle[0];vv=np.mean([d[1] for d in bundle],0);aa=np.mean([d[2] for d in bundle],0)
            for f in ('both',*FAM):
                for n in ('all',*BUD):
                    mask=subset(b,f,n=n);tr=summ(b,vv,aa,gt,mask);tr['pose_swap_L2_rad']=np.mean([np.linalg.norm(d[2][:,0]-d[2][:,1],axis=-1)[mask].mean() for d in bundle]);cross.append(dict(dataset=bname,model=m,seed='mean',family=f,budget=n,**tr));
                    for s,d in zip(SEEDS,bundle):cross.append(dict(dataset=bname,model=m,seed=s,family=f,budget=n,**summ(b,d[1],d[2],gt,mask)))
    for kind in ('K2','K3'):
        for step in (300,1000,3000,6000):
            b,v,a,g,nvalid=result(f'{kind}_step{step}',7201);gl=rows(TMP/f'gradient_{kind}_{step}.csv');interval=[r for r in gl if int(r['step'])>=({300:0,1000:300,3000:1000,6000:3000}[step])];sums=lambda k:sum(float(r[k]) for r in interval);d=dict(grade_window_end=step,records=len(interval),clip350_fraction=sums('hits_clipped_350')/max(1,sums('hit_count')),**{k:sums(k)/len(interval) for k in ('probe_encoder_grad','attention_grad','hit_upstream_grad','hit_distal_grad','free_upstream_grad','free_distal_grad')});diag.append(dict(kind=kind,scope='periodic_train_batches',**d))
            for f in FAM:
                for n in ('all',*BUD):
                    mask=subset(b,f,n=n);out=summ(b,v,a,g,mask);pv=np.var(a[mask,0],axis=0);gv=np.var(g[mask],axis=0);y=a[:,0].reshape(20,8,2,24,8);yy=g.reshape(20,8,2,24,8);ind=b[:,1]//4==FAM.index(f); dd=np.linalg.norm(a[:,0]-a[:,1],axis=1);gtpair=np.linalg.norm(yy[:,:,0]-yy[:,:,1],axis=-1);conv.append(dict(kind=kind,seed=7201,step=step,family=f,budget=n,predicted_angle_variance_rad2=pv.mean(),gt_angle_variance_rad2=gv.mean(),within_pair_GT_variation_rad=gtpair[:,4*FAM.index(f):4*FAM.index(f)+4].mean(),no_valid_fraction=np.mean(nvalid[mask,0]==0),swap_gate_diff_fraction=np.mean((nvalid[mask,0]>0)!=(nvalid[mask,1]>0)),**out))
    for f in FAM:
        rg=[r for r in rows(OUT/'geometry_alignment.csv') if r['family']==f];total=sum(int(r['hits']) for r in rg);q=[r for r in rg if r['common_hit_range_abs_m']!=''];rec=sum(int(r['true_hit_recalled']) for r in q);near=allhit=0
        for i in VAL:
            d=load(i,'data')
            for k in range(FAM.index(f)*4,FAM.index(f)*4+4):
                tag=f'p{k}_';j=d[tag+'j'];x=d[tag+'obs'];
                for st in (0,1):
                    h=x[st][(x[st,...,8]>.5)&(x[st,...,9]>.5)];y=h[:,:3]+h[:,3:6]*h[:,7:8];dist=np.full(len(y),np.inf)
                    for side in (0,1):
                        for left,right in [(PAR,MID),(MID,END)]:
                            v=j[st,left[FAM.index(f)][side]];seg=j[st,right[FAM.index(f)][side]]-v;w=y-v;dseg=np.linalg.norm(w-np.clip(w@seg/(seg@seg),0,1)[:,None]*seg,axis=-1);dist=np.minimum(dist,dseg)
                    near+=int((dist<.08).sum());allhit+=len(y)
        diag.append(dict(kind='frozen_K1',scope='validation_unaligned',family=f,measured_hits=total,fraction_hits_within80mm_intended_chain=near/allhit,fraction_hits_within50mm_hidden_vertices=sum(int(r['near_hidden_surface_50mm']) for r in rg)/total,common_hit_recall=rec/total,common_hit_MAE_m=sum(int(r['true_hit_recalled'])*float(r['common_hit_range_abs_m']) for r in q)/max(1,rec),root_camera_offset_m_GT_diagnostic=np.mean([float(r['gt_diagnostic_root_offset_m']) for r in rg])))
    if (TMP/'score_new_K1_7201.npz').exists():gate_rows(diag)
    put(OUT/'cross_evaluation.csv',cross);put(OUT/'geometry_gradient_diagnostics.csv',diag);put(OUT/'training_convergence.csv',conv);print('phase1 complete',flush=True)

def gate_rows(diag):
    b,v,_,_,nv=result('K1',7201);_,p,_,_,_=result('R0',7201);_,rgb,_,_,_=result('RGB',7201)
    for f in FAM:
        for n in BUD:
            sel=subset(b,f,n=n);diag.append(dict(kind='K1_gate',scope='historical_gate_vs_unconditional_prior',family=f,budget=n,no_valid_fraction=np.mean(nv[sel,0]==0),swapped_gate_disagreement=np.mean((nv[sel,0]>0)!=(nv[sel,1]>0)),shuffled_gate_disagreement=np.mean((nv[sel,0]>0)!=(nv[sel,2]>0)),historical_gate_minus_unconditional_correct_mm=(v[sel,0,0]-p[sel,0,0]).mean(),historical_null_minus_unconditional_mm=(v[sel,3,0]-p[sel,3,0]).mean(),rgb_minus_unconditional_mm=(rgb[sel,0,0]-p[sel,0,0]).mean()))

def select():
    bb,rv,_,_,_=result('R0',7201);r=[];chosen=[]
    for m in ('R1','R2','R3','R4'):
        b,v,a,gt,_=result(m,7201);mask=np.ones(len(b),bool);assert np.array_equal(bb,b);d={}
        for f in FAM:
            mask=subset(b,f,n=10);ids=byid(b,v,mask);ref=byid(b,rv,mask);adv=cint(ids[:,1,0]-ids[:,0,0]);gain=cint(ref[:,0,0]-ids[:,0,0]);pct=100*gain[0]/ref[:,0,0].mean();d[f]=adv[0]>=5 and gain[0]>0 and adv[1]>0;r.append(dict(model=m,family=f,seed=7201,pve_mm=ids[:,0,0].mean(),advantage_mm=adv[0],adv_lo95=adv[1],adv_hi95=adv[2],prior_gain_mm=gain[0],pct_gain=pct,screen=d[f]))
        if m!='R4' and any(d.values()):chosen.append(m)
    if chosen:chosen.append('R4')
    put(OUT/'pilot_screen.csv',r);dump(OUT/'shortlist.json',dict(train=chosen,definition='pilot at ten attempts, at least one family: positive correct gain over R0, >=5mm swapped advantage and positive identity-bootstrap lower bound. Include matched R4 for shortlisted methods. Final targets stricter.'));print('pilot screen',chosen,r,flush=True)

def final():
    short=json.loads((OUT/'shortlist.json').read_text())['train'];diag=rows(OUT/'geometry_gradient_diagnostics.csv');
    controls=['R2'] if 'R3' in short and 'R2' not in short else []
    for m in controls:
        for s in SEEDS[1:]:
            deadline=time.monotonic()+3600
            while not (TMP/f'score_new_{m}_{s}.npz').exists():
                if time.monotonic()>deadline:raise TimeoutError('missing no-pair matched control')
                time.sleep(3)
    if not any(r['kind']=='K1_gate' for r in diag):gate_rows(diag);put(OUT/'geometry_gradient_diagnostics.csv',diag)
    out=[];cf=[];per=[];primary=[];sel=[];table={};lock={};base_by={s:result('R0',s)[1] for s in SEEDS};
    for m in ('RGB','R0','R1','R2','R3','R4','R5'):
        seeds=SEEDS if m in short+controls or m in ('R0','R5') else (7201,);packs=[result(m,s) for s in seeds];b=packs[0][0];gt=packs[0][3];vv=np.mean([p[1] for p in packs],0);ref=np.mean([base_by[s] for s in seeds],0);aa=packs[0][2];xd=np.mean([np.linalg.norm(p[2][:,0]-p[2][:,1],axis=1) for p in packs],0);table[m]=(b,vv,ref,xd);lock[m]={};
        for f in ('both',*FAM):
            for n in ('all',*BUD):
                mask=subset(b,f,n=n);v=byid(b,vv,mask);priorv=byid(b,ref,mask);gain=cint(priorv[:,0,0]-v[:,0,0]);adv=cint(v[:,1,0]-v[:,0,0]);row=dict(model=m,seeds=len(seeds),family=f,budget=n,correct_mm=v[:,0,0].mean(),K1_mm=priorv[:,0,0].mean(),prior_gain_mm=gain[0],gain_lo95=gain[1],gain_hi95=gain[2],pct_gain=100*gain[0]/priorv[:,0,0].mean(),swapped_adv_mm=adv[0],adv_lo95=adv[1],adv_hi95=adv[2],visible_minus_K1_mm=(v[:,0,5]-priorv[:,0,5]).mean(),pose_swap_L2_rad=xd[mask].mean());primary.append(row);lock[m][f,n]=row
                for s,p in zip(seeds,packs):
                    y=byid(b,p[1],mask);g=byid(b,base_by[s]-p[1],mask);q=cint(y[:,1,0]-y[:,0,0]);per.append(dict(method=m,seed=s,family=f,budget=n,correct_mm=y[:,0,0].mean(),gain_mm=g[:,0,0].mean(),gain_pct=100*g[:,0,0].mean()/(y[:,0,0]+g[:,0,0]).mean(),adv_mm=q[0],adv_lo95=q[1],adv_hi95=q[2],residual_overcorrect_fraction=np.mean(p[1][mask,0,0]>base_by[s][mask,0,0]+1),pose_swap_L2_rad=np.linalg.norm(p[2][mask,0]-p[2][mask,1],axis=1).mean()))
        for f in FAM:
            for proto in ('A1','A2'):
                for pol in ('random','distributed'):
                    for n in BUD:
                        for sub in ('all','distinguishable','indistinguishable'):
                            mask=subset(b,f,proto,pol,n,sub)
                            if not mask.any():continue
                            y=byid(b,vv,mask);gg=byid(b,ref-vv,mask);rv=dict(method=m,seeds=len(seeds),family=f,protocol=proto,policy=pol,budget=n,subset=sub,identities=len(y),observations=int(mask.sum()),pose_swap_L2_rad=xd[mask].mean());
                            for j,mode in enumerate(MODES):
                                row=dict(**rv,mode=mode);row['gain_over_prior_mm'],row['gain_lo95'],row['gain_hi95']=cint(gg[:,j,0]);
                                for h,k in enumerate(METRICS):row[k],row[k+'_lo95'],row[k+'_hi95']=cint(y[:,j,h]);
                                out.append(row)
                                if j:
                                    diff,lo,hi=cint(y[:,j,0]-y[:,0,0]);cf.append(dict(**rv,contrast=mode+'_minus_correct',advantage_mm=diff,lo95=lo,hi95=hi))
    put(OUT/'residual_reconstruction.csv',out);put(OUT/'counterfactual_results.csv',cf);put(OUT/'per_seed_results.csv',per);put(OUT/'decision_metrics.csv',primary);GO={}
    for f in FAM:
        GO[f]=[]
        for m in short:
            if m=='R4':continue
            r=lock[m][f,10];vs=[v for v in per if v['method']==m and v['family']==f and v['budget']==10];trend=all(lock[m][f,b]['swapped_adv_mm']>=lock[m][f,a]['swapped_adv_mm']-.5 for a,b in zip(BUD,BUD[1:]));ok=r['pct_gain']>=10 and r['swapped_adv_mm']>=10 and r['adv_lo95']>0 and r['gain_lo95']>0 and trend and r['visible_minus_K1_mm']<=1 and len(vs)==3 and all(v['adv_mm']>0 and v['gain_mm']>0 for v in vs);sel.append(dict(family=f,method=m,go=bool(ok),nondecreasing_with_0_5mm_tolerance=trend,**{k:r[k] for k in ('pct_gain','swapped_adv_mm','gain_lo95','adv_lo95','visible_minus_K1_mm')}));
            if ok:GO[f].append(m)
    dump(OUT/'decision.json',dict(go=GO,rules=sel,private_only=True,official_or_reserved_used=False));
    candidates=GO['knee'] or [m for m in short if m!='R4'] or ['R1','R2','R3'];name=max(candidates,key=lambda m:lock[m]['knee',10]['swapped_adv_mm']);from delivery23 import draw,write_report;draw(name);write_report(lock,GO,name,short);print('complete',GO,flush=True)

if __name__=='__main__':{'phase1':phase1,'select':select,'final':final}[sys.argv[1]]()
