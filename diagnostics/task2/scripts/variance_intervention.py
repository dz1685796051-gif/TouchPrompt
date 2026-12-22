"""Paired, inference-only variance intervention on the locked full-frame validation groups."""
from protocol import BUDGET, MULT, choose, np, output, table
import os
import cv2
import torch
from touchprompt.bridge import cache_rgb, conditioned_metric, metric_inputs
from touchprompt.checkpoints import load_adapter
from touchprompt.evaluation import scores, vertices
from touchprompt.upstream import build


def image(meta):
    path=meta['image']
    data=cv2.imread(str(path),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if data is None: raise FileNotFoundError(path)
    return cv2.cvtColor(data,cv2.COLOR_BGR2RGB)


def array(x): return x.detach().cpu().numpy()


def rms(x): return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))


def lengths(x): return np.linalg.norm(x,axis=-1)


class ActivationProbe:
    def __init__(self,a):
        self.values={}; self.handles=[]
        for name,module in [('encoder_linear',a.base.encoder[0]),('encoder_pre_ln',a.base.encoder[2]),
                            ('encoder',a.base.encoder),('attn',a.base.attn),('local_tokens',a.base.output),
                            ('metric_hidden',a.metric_camera[1])]:
            def hook(_module,_inputs,output,key=name):
                tensor=output[0] if isinstance(output,tuple) else output
                self.values.setdefault(key,[]).append(array(tensor).copy())
            self.handles.append(module.register_forward_hook(hook))

    def collect(self):
        v=self.values; self.values={}
        for name in ('encoder_linear','encoder_pre_ln','encoder'):
            assert len(v[name])==2 and np.array_equal(*v[name])
        assert len(v['attn'])==2 and len(v['local_tokens'])==len(v['metric_hidden'])==1
        return {**{k:v[k][0] for k in ('encoder_linear','encoder_pre_ln','encoder','local_tokens','metric_hidden')},
                'local_attn':v['attn'][0],'metric_attn':v['attn'][1]}

    def close(self):
        for h in self.handles:h.remove()


def measure(est,a,probe,m,z,budgets,multipliers):
    ev=z['ev']; v0=z['v0']; gt=z['gt']; f=z['F']; g=z['G']; mask=z['mask']; gtmask=z['gtmask']
    assert ev.shape==(m['actual_n'],15) and (ev[:,-1]==1).all() and np.all(ev[:,11:14]==np.float32(1.8e-5))
    assert (ev[:,10]==np.float32(.9)).all() and np.array_equal(f,est.faces)
    if m['domain']=='synthetic': assert np.array_equal(f,g) and len(gt)==len(v0)
    def score(v):return scores(v,f,gt,g,mask,gtmask)['Cam_P2S_untouched_mm']
    cache=cache_rgb(est,image(m),z['K']); rgb=cache['output']; t0=array(rgb['pred_cam_t'])[0]
    q,raw=metric_inputs(est.model,cache,a.kind); qerr=np.max(np.abs(array(q)[0]-z['p2_q'])); rerr=np.max(np.abs(array(raw)[0]-z['p2_raw']))
    rgb_err=np.max(np.abs(vertices(rgb)-v0)); terr=np.max(np.abs(t0-z['cam_t0']))
    assert max(rgb_err,terr)<1e-5 and max(qerr,rerr)<1e-4, (m['key'],rgb_err,terr,qerr,rerr)
    source=torch.from_numpy(ev[None]).to(cache['q'].device); original=source.clone(); rgb_score=score(v0)
    out,d=conditioned_metric(est.model,cache,a,source[:,:0]); assert out is rgb and torch.count_nonzero(d)==0 and not probe.values
    meta=dict(case=m['key'],domain=m['domain'],group=m['group'],split=m['split'],view=m['view'],rgb_replay_max_mm=1000*rgb_err,
              t0_replay_max_mm=1000*terr,q_replay_max=qerr,pose_replay_max=rerr,rgb_Cam_P2S_mm=rgb_score)
    rows=[dict(**meta,requested_n=0,actual_n=0,multiplier=None,delta_norm_mm=0.,local_mean_vs_rgb_mm=0.,Cam_P2S_untouched_mm=rgb_score)]
    for n in sorted((n for n in budgets if n),reverse=True):
        reference=None
        for k in [1,*[k for k in multipliers if k!=1]]:
            fixed=source[:,:n]; e=fixed.clone(); e[...,11:14]*=k
            assert torch.equal(e[...,:11],fixed[...,:11]) and torch.equal(e[...,14:],fixed[...,14:])
            out,d=conditioned_metric(est.model,cache,a,e); acts=probe.collect(); dc=array(d)[0]*1000
            local=array(out['pred_vertices'])[0]+t0; full=vertices(out)
            np.testing.assert_allclose(full,local+dc/1000,rtol=0,atol=3e-6)
            err=score(full); var=float(e[0,0,11]); scaled=float((e*a.base.scales)[0,0,11]); pose_replay=None
            if n==len(ev) and k==1:
                pose_replay=float(abs(local-z['p2_v']).max())*1000
                assert pose_replay<.01, (m['key'],pose_replay)
            if k==1:reference=(dc.copy(),local.copy(),err,acts)
            dref,lref,eref,aref=reference
            shift=(local-lref)*1000; row=dict(**meta,requested_n=n,actual_n=int((e[0,:,-1]>.5).sum()),multiplier=k,
                raw_variance_m2=var,scaled_variance=scaled,delta_x_mm=dc[0],delta_y_mm=dc[1],delta_z_mm=dc[2],delta_norm_mm=lengths(dc),
                delta_change_vs_1x_mm=lengths(dc-dref),local_mean_vs_rgb_mm=lengths(local-v0).mean()*1000,
                local_mean_change_vs_1x_mm=lengths(shift).mean(),local_p90_change_vs_1x_mm=np.quantile(lengths(shift),.9),
                centered_local_change_vs_1x_mm=lengths(shift-shift.mean(0)).mean(),local_replay_max_mm=pose_replay,
                Cam_P2S_untouched_mm=err,Cam_P2S_minus_1x_mm=err-eref,Cam_P2S_minus_rgb_mm=err-rgb_score)
            if m['domain']=='synthetic':row['untouched_corresponding_PVE_mm']=lengths(full[mask]-gt[mask]).mean()*1000
            for layer,val in acts.items():
                row[layer+'_rms']=rms(val);row[layer+'_change_rms']=rms(val-aref[layer]);row[layer+'_maxabs']=np.max(abs(val))
            assert all(np.isfinite(v) for v in row.values() if isinstance(v,(float,np.floating)))
            rows.append(row)
    assert torch.equal(source,original)
    return sorted(rows,key=lambda r:(r['requested_n'],r['multiplier'] or 0))


def main():
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(2212)
    dest=output();cases=choose();budgets=BUDGET;multi=MULT
    assert len(cases)==10 and len({m['group'] for m in cases})==10
    assert all(sum(m['domain']==domain for m in cases)==5 for domain in ('synthetic','real'))
    est=build(os.environ['SAM_ASSETS'],'cuda');adapter=load_adapter('P2-Hybrid-Metric',device='cuda').requires_grad_(False);probe=ActivationProbe(adapter);rows=[]
    try:
        with torch.no_grad():
            for m in cases:
                with np.load(m['path'],allow_pickle=False) as z:rows.extend(measure(est,adapter,probe,m,z,budgets,multi))
                print(m['key'],len(rows),'rows',flush=True)
    finally:probe.close()
    assert len(rows)==len(cases)*(1+(len(budgets)-1)*len(multi))
    tmp=dest/'variance_sensitivity.complete.csv';table(tmp,rows);tmp.replace(dest/'variance_sensitivity.csv')


if __name__=='__main__': main()
