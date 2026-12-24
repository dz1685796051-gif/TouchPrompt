"""Single-seed supplemental validation. No GT metadata enters predict()."""
import collections,csv,hashlib,itertools,json,os,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from learn import (OUT,TRAIN,DEV,SEED,STAGES,METHODS,IDS,motions,Adapter,observations,predict,get_masks,torch,nnf,table,setup)
from shoulder import score

ORDER=np.array([(k,s) for k in range(4) for s in (0,5)])

def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))

def save_table(p,rows):
    tmp=p.with_suffix('.partial');table(tmp,rows);tmp.replace(p)

def save_json(p,x):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)

def sig(*items):
    h=hashlib.sha256()
    for x in items:
        b=x if isinstance(x,bytes) else np.ascontiguousarray(x).tobytes();h.update(len(b).to_bytes(8,'little'));h.update(b)
    return h.hexdigest()

def ident(p):return int(p.parts[-4][1:])
def tag(p):return '/'.join(p.parts[-4:])
@lru_cache(maxsize=2500)
def tokens(p):
    with np.load(p/'tokens.npz') as z:
        assert np.array_equal(z['ordering'],ORDER);a=z['x'];assert a.shape==(8,2,15) and np.isfinite(a).all();return a

@lru_cache(maxsize=2500)
def visible_key(p):
    j=json.loads((p/'frame.json').read_text());return (j['rgb_sha'],j['depth_sha'],j['K_sha'],tuple(j['box']),json.dumps(j['model'],sort_keys=True))

def precise_key(p,k):
    src=p.parent/'static'; h=[]
    for frame in (src,p):
        with np.load(frame/'frame.npz') as z:h.extend([z['K'],z['T_optical_from_base'],z['affine'],z['scale']]);h.append((frame/'input.png').read_bytes())
    with np.load(src/'commands.npz') as z:h.extend([z[n][k] for n in ('origin','direction','max_travel','planned','valid')])
    h.append((p/'registration.json').read_bytes());return sig(*h)

def split_and_controls(d,subset=None,*,audit_dir=None):
    supplemental=audit_dir if audit_dir is not None else d/'audit_single_seed';supplemental.mkdir(exist_ok=True);full=d.name=='full'; allpaths=sorted(x.parent for x in d.glob('M*/p*/o*/*/tokens.npz'));train={p for p in allpaths if ident(p) in TRAIN};dev={p for p in allpaths if ident(p) in DEV};assert len(train)+len(dev)==len(allpaths);assert train.isdisjoint(dev)
    if full:
        expected={d/f'M{i:03}'/f'p{k:02}'/f'o{o}'/m for i in (*TRAIN,*DEV) for k in range(10) for o in (0,1) for m in motions};assert set(allpaths)==expected
    sequences=lambda ps:{p.parent for p in ps};assert sequences(train).isdisjoint(sequences(dev));assert {ident(p) for p in train}.isdisjoint(ident(p) for p in dev)
    def fingerprints(paths):
        ids={};histories=set()
        for seq in sorted(sequences(paths)):
            hist=tuple(visible_key(seq/m)[:2] for m in motions);histories.add(hist)
            with np.load(seq/'static/eval_only.npz') as z:h=sig(z['shape'])
            i=ident(seq/'static');assert ids.setdefault(i,h)==h
        return set(ids.values()),histories
    tr,th=fingerprints(train);dv,dh=fingerprints(dev);assert not tr&dv and not th&dh;assert len(tr)==len({ident(p) for p in train}) and len(dv)==len({ident(p) for p in dev})
    paths=sorted(dev if subset is None else subset);assert set(paths)<=dev
    metadata=dict(train_identities=len(tr),dev_identities=len(dv),train_sequences=len(sequences(train)),dev_sequences=len(sequences(dev)),train_frames=len(train),dev_frames=len(dev),shape_overlap=0,visible_sequence_overlap=0,sequence_unit='identity/pose/occlusion; four alternative t1 branches from shared t0',bootstrap_unit='identity',formal_token_sources=['estimated','stale'],oracle='geometry diagnostics only',time_contract='static t0 -> same-sequence branch at query time, never another t1',allowlist_input=['SAM cache of query frame','RGBD prior and scale','15D observable attempted contact'],GT='evaluation/supervision or physical simulator only, never target/motion/GT face as model input');save_json(supplemental/'split.json',metadata)
    pools=collections.defaultdict(list); coarse=collections.defaultdict(list); donors={};strict={};rng=np.random.default_rng(SEED)
    for p in paths:
        x=tokens(p)
        for n in range(8):pools[(n,p.name,p.parent.name,bool(x[n,0,-1]))].append((p,n))
        coarse[(visible_key(p.parent/'static'),visible_key(p),p.name=='static')].append(p)
    for group in pools.values():
        # Group by identity, then rotate by the largest block: a bijection if no block dominates.
        blocks=collections.defaultdict(list)
        for p,n in group:blocks[ident(p)].append((p,n))
        keys=list(blocks);rng.shuffle(keys)
        for key in keys:rng.shuffle(blocks[key])
        ordered=[item for key in keys for item in blocks[key]];offset=max(map(len,blocks.values()))
        for ix,a in enumerate(ordered):
            b=ordered[(ix+offset)%len(ordered)]
            if ident(a[0])!=ident(b[0]):donors[a]=b
    for group in coarse.values():
        if len(group)<2:continue
        for k in range(4):
            exact=collections.defaultdict(list)
            for p in group:exact[precise_key(p,k)].append(p)
            for candidates in exact.values():
                for a,b in zip(candidates[::2],candidates[1::2]):
                    if a.parent==b.parent:continue
                    # Only the scoring-side pair validator sees hidden world differences.
                    with np.load(a/'eval_only.npz') as A,np.load(b/'eval_only.npz') as B:
                        if np.linalg.norm(A['v'][IDS[k^1]]-B['v'][IDS[k^1]])<1e-5:continue
                    for n in (k*2,k*2+1):
                        if np.array_equal(tokens(a)[n,0],tokens(b)[n,0]):continue
                        strict[a,n]=(b,n);strict[b,n]=(a,n)
    save_json(supplemental/'pair_contract.json',dict(validation_frames=len(paths),attempt_noise_queries=len(paths)*8,shuffled_eligible=len(donors),strict_matched_queries=len(strict),strict_swapped_status='audited_pairs' if strict else 'NA: no pair passed identical observed history, camera, crop, locked command and distinct hidden outcome gates',shuffle='fixed derangement within k/noise/motion/occlusion/estimated-validity across dev identities; unmatched retained in main, contrast coverage separate',positive_advantage='error(control) minus error(correct)'))
    return paths,(donors,strict)

INFO={m:dict(explicit_uv=m not in ('no_uv','prior_only'),fourier_uv=False,uv_attention_bias=m not in ('no_uv','prior_only'),uv_local_selection=False,visual_keys='all 1024; no hard local lookup',visibility=m!='prior_only',event_3d=m!='prior_only',visual_camera='same RGB-D prior, SAM tokens, calibration and crop',motion='stale' if m=='no_history' else 'estimated',decoder_suffix=m!='external',valid_gate='same observed gate except no_history uses stale validity') for m in METHODS}

def wrong_uv(e):
    w=e.clone();w[...,:2]=torch.remainder(w[...,:2]+w.new_tensor([.5,.5]),1.);assert torch.equal(w[...,2:],e[...,2:]);return w

def metric(v,g,k,mask,far,faces,valid):
    err=v-g;l=np.linalg.norm(err,axis=1);pair=IDS[2*(k//2):2*(k//2)+2];roi=err[mask]; face=faces;vtri=v[face];gtri=g[face];a=np.cross(vtri[:,1]-vtri[:,0],vtri[:,2]-vtri[:,0]);b=np.cross(gtri[:,1]-gtri[:,0],gtri[:,2]-gtri[:,0]);den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);ok=den>1e-12;dot=(a[ok]*b[ok]).sum(1)/den[ok];assert ok.any();return dict(**score(v[pair],g[pair],(k%2)^1),**{f'v{ix}_mm':float(l[ix]*1000) for ix in IDS},roi_pve_mm=float(np.linalg.norm(roi,axis=1).mean()*1000),far_pve_mm=float(l[far].mean()*1000),local_detranslated_pve_mm=float(np.linalg.norm(roi-roi.mean(0),axis=1).mean()*1000),roi_normal_deg=float(np.rad2deg(np.arccos(np.clip(dot,-1,1))).mean()),normal_faces=int(ok.sum()),after_global_translation_alignment_mm=float(np.linalg.norm((err-err.mean(0))[IDS[k^1]])*1000),input_valid=int(valid))

def validate_snapshot(d,est,step,paths,controls,smoke=False,*,batch_prepare=None,shard=None):
    donors,strict=controls;F=np.load(d/'faces.npy');masks=get_masks(F);faces=[F[np.all(m[F],axis=1)] for m,_ in masks];models={};out=d/'audit_single_seed'/f'snapshot_{step}';out.mkdir(exist_ok=True)
    if shard is None:save_json(out/'model_information.json',INFO)
    for name in METHODS:
        net=Adapter(name).cuda().eval();ck=torch.load(d/'learning'/f'{name}_{SEED}'/f'step_{step:06}.pt',weights_only=False,map_location='cpu');net.load_state_dict(ck['model']);net.observe_attention=True;models[name]=net
    with torch.no_grad():
        for p in paths:
            target=out/(tag(p).replace('/','_')+'.csv');legacy=p/f'learned_{SEED}_{step}.csv'
            if shard is not None and not shard.accept(p,target,legacy):continue
            if shard is None and target.exists() and (legacy.exists() or smoke):continue
            c,raw,prior,scale,x=observations(p);au=csvrows(p/'attempts.csv');gg=np.load(p/'eval_only.npz')['v'];assert len(au)==4;reg=json.loads((p/'registration.json').read_text())['matrix'] is not None; rows=[];original=[]
            prepared=batch_prepare(est,models,c,prior,scale,x,p,controls) if batch_prepare else None
            for n,(k,noise) in enumerate(ORDER):
                a=au[k];meta=dict(frame=tag(p),attempt=a['attempt'],side=k//2,input_member=k%2,noise_mm=noise,seed=SEED,step=step,budget=1,hit=int(a['hit']=='True'),valid_command=int(a['valid_command']=='True'),usable=int(a['hit']=='True' and a['valid_command']=='True'),reg_ok=int(reg),**{h:int(a[h]=='True') for h in ('contam20','contam30','contam50')});assert a['attempt']==f'{tag(p.parent/"static")}:{k}';
                def run(net,e):
                    if prepared is not None:return prepared(net,e)
                    net.observed_attention=None;pred=predict(est,net,c,raw,prior,scale,e);att=net.observed_attention
                    return pred.cpu().numpy(),att
                def result(method,v,e,**info):
                    return dict(**meta,method=method,**metric(v,gg,k,*masks[k//2],faces[k//2],bool(e[0,0,-1])),**info)
                for name,net in models.items():
                    e=x[n,int(name=='no_history')].reshape(1,1,-1);v,attention=run(net,e);valid=bool(e[0,0,-1]);entry=result(name,v,e);original.append(entry);row=dict(entry)
                    if attention is not None:
                        weights,counts=attention;assert counts==(1,1024,1024);w=weights.flatten();row.update(queries=counts[0],keys=counts[1],values=counts[2],effective_keys=float(torch.exp(-(w*w.clamp_min(1e-30).log()).sum())))
                    rows.append(row)
                    if name not in ('prompt','no_uv'):continue
                    modified=wrong_uv(e);v2,att2=run(net,modified) if valid else (v,None);tv=float((weights-att2[0]).abs().sum()*.5) if attention is not None else None;change=float(np.linalg.norm(v2[IDS]-v[IDS],axis=1).mean()*1000)
                    if name=='no_uv' and valid:assert tv==0 and np.array_equal(v2,v),'no-UV consumes UV'
                    rows.append(result(name+'_wrong_uv',v2,modified,attention_TV=tv,mean_four_point_change_mm=change,uv_only=True))
                    if name!='prompt':continue
                    for label,mapping in [('shuffled',donors),('strict_swapped',strict)]:
                        if (p,n) not in mapping:continue
                        peer,pn=mapping[p,n]; assert p!=peer;donor=e.new_tensor(tokens(peer)[pn,0]).reshape(1,1,-1);pv,pa=run(net,donor);rows.append(result(label,pv,donor,donor=tag(peer),donor_row=pn,mean_four_point_change_mm=float(np.linalg.norm(pv[IDS]-v[IDS],axis=1).mean()*1000),attention_TV=float((attention[0]-pa[0]).abs().sum()*.5) if attention is not None and pa is not None else None))
            assert len(original)==40
            if shard is not None:
                shard.finish(p,target,legacy,rows,original);continue
            if not legacy.exists() and not smoke:save_table(legacy,original)
            save_table(target,rows)
    observations.cache_clear()
    if shard is None:summarize(d,step,paths,smoke)

def summarize(d,step,paths,smoke):
    out=d/'audit_single_seed'/f'snapshot_{step}';metrics=['untouched_mm','center_mm','span_mm','roi_pve_mm','far_pve_mm','local_detranslated_pve_mm','roi_normal_deg',*[f'v{i}_mm' for i in IDS],'input_valid','hit','valid_command'];agg=collections.defaultdict(list);paired=collections.defaultdict(list); unique={}; single=collections.defaultdict(list)
    for p in paths:
        f=out/(tag(p).replace('/','_')+'.csv'); groups=collections.defaultdict(dict)
        rows=csvrows(f)
        if not smoke:
            geometry=csvrows(p/'geometry.csv');assert len(geometry)==56
            rows.extend(dict(r,seed=str(SEED),step=str(step)) for r in geometry)
        for r in rows:
            key=(r['frame'],r['attempt'],r['noise_mm'],r['seed'],r['step']);method=r['method'];assert method not in groups[key];groups[key][method]=r;agg[ident(p),method].append([float(r[m]) for m in metrics]);unique[r['attempt']]=(int(r['hit']),int(r['valid_command']));
            if (r.get('queries') or r.get('attention_TV')) and r['input_valid']=='1':
                for name in ('queries','keys','values','effective_keys','attention_TV','mean_four_point_change_mm'):
                    if r.get(name) not in (None,''):single[method,name].append(float(r[name]))
        assert set(groups)=={(tag(p),f'{tag(p.parent/"static")}:{k}',str(s),str(SEED),str(step)) for k,s in ORDER}
        for key,rr in groups.items():
            assert all(m in rr for m in METHODS)
            for name in ('prior_only','no_uv','shuffled','strict_swapped','prompt_wrong_uv'):
                if name in rr:paired[ident(p),name].append(float(rr[name]['untouched_mm'])-float(rr['prompt']['untouched_mm']))
    per=[dict(identity=i,method=m,attempt_noise_frames=len(values),**dict(zip(metrics,np.mean(values,0)))) for (i,m),values in agg.items()];save_table(out/'by_identity.csv',per);overall=[]
    for m in sorted(set(r['method'] for r in per)):
        vals=sorted((r for r in per if r['method']==m),key=lambda r:r['identity']);a=np.array([[r[k] for k in metrics] for r in vals]);rng=np.random.default_rng(SEED);samples=a[rng.integers(len(a),size=(4000,len(a)))].mean(1);interval=np.percentile(samples,[2.5,97.5],axis=0);record=dict(method=m,identities=len(vals),**dict(zip(metrics,a.mean(0))));record.update({k+suffix:float(bound) for bounds,suffix in zip(interval,('_lo95','_hi95')) for k,bound in zip(metrics,bounds)});overall.append(record)
    save_table(out/'evaluation.csv',overall)
    if single:save_table(out/'single_touch.csv',[dict(method=m,metric=k,valid_rows=len(v),mean=np.mean(v),minimum=np.min(v),maximum=np.max(v)) for (m,k),v in sorted(single.items())])
    bs=[];gains={}
    for name in ('prior_only','no_uv','shuffled','strict_swapped','prompt_wrong_uv'):
        data=[v for (i,m),v in sorted(paired.items()) if m==name];mean=np.array([np.mean(v) for v in data]);res=dict(reference=name,paired_rows=sum(map(len,data)),identities=len(data),advantage_mm=None,lo95=None,hi95=None)
        if len(mean):
            rng=np.random.default_rng(SEED);b=mean[rng.integers(len(mean),size=(4000,len(mean)))].mean(1);res.update(advantage_mm=float(mean.mean()),lo95=float(np.percentile(b,2.5)),hi95=float(np.percentile(b,97.5)))
        gains[name]=res['advantage_mm'];bs.append(res)
    save_table(out/'paired_advantage.csv',bs);a=list(unique.values());save_json(out/'raw_attempts.json',dict(unique_attempts=len(a),hits=sum(z[0] for z in a),raw_hit_rate=np.mean([z[0] for z in a]),invalid_command_rate=1-np.mean([z[1] for z in a]),effective_model_invalid_fraction=1-next(r['input_valid'] for r in overall if r['method']=='prompt'),all_failed_retained=True)); curves=[]
    for m in METHODS:
        ck=d/'learning'/f'{m}_{SEED}'/f'step_{step:06}.pt';logs=torch.load(ck,weights_only=False,map_location='cpu')['losses'];last=logs[-1]; window=logs[-min(100,len(logs)):];val=next(r for r in overall if r['method']==m);r=dict(method=m,step=step,seed=SEED,training_loss_m=last['loss_m'],mean_last100_training_loss_m=float(np.mean([l['loss_m'] for l in window])),validation_four_target_mean_mm=np.mean([val[f'v{i}_mm'] for i in IDS]),untouched_mm=val['untouched_mm']);
        for k in ('prompt_encoder_grad_l2','cross_attention_grad_l2','injection_residual_l2'):
            r[k]=last.get(k);v=[l[k] for l in window if l.get(k) is not None];r['mean_last100_'+k]=float(np.mean(v)) if v else None
        if m=='prompt':r.update(correct_vs_swapped_mm=gains['strict_swapped'],correct_vs_shuffled_mm=gains['shuffled'],full_vs_learned_prior_mm=gains['prior_only'],full_vs_no_uv_mm=gains['no_uv'])
        curves.append(r)
    save_table(out/'learning_snapshot.csv',curves);allcurves=[]
    for f in sorted(out.parent.glob('snapshot_*/learning_snapshot.csv'),key=lambda f:int(f.parent.name.split('_')[-1])):allcurves.extend(csvrows(f))
    save_table(out.parent/'snapshot_curve.csv',allcurves);return curves

if __name__=='__main__':
    d=OUT/'pilot';sample=[d/f'M{i:03}'/'p00'/'o0'/'static' for i in (130,131)];paths,maps=split_and_controls(d,sample);validate_snapshot(d,setup(SEED),8,paths,maps,smoke=True)
