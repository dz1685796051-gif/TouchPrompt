from learn import *

def main():
    d=OUT/'pilot'; names=('prompt','prior_only');est=setup(SEED);p=d/'M130/p00/o0/static';c,raw,prior,sc,gt,obs=loadframe(p);net=Adapter('prompt').cuda().eval();net.load_state_dict(torch.load(d/'learning/prompt_7201/step_000008.pt',weights_only=False)['model']);ix=torch.nonzero(obs[:,0,-1]>0).reshape(-1)[0].item();e=obs[ix,0].reshape(1,1,-1);blank=e*0
    with torch.no_grad():
        bare,_=suffix_forward(est.model,c);no_op=(bare['pred_vertices'][0]+bare['pred_cam_t'][0])*sc;fallback=predict(est,net,c,raw,prior,sc,blank);nonempty=predict(est,net,c,raw,prior,sc,e);assert torch.equal(fallback,prior);mm=lambda a:float(torch.linalg.norm(a,dim=-1).max()*1000);audit=dict(case='/'.join(p.parts[-4:]),truly_empty_gate_exact=bool(torch.equal(fallback,prior)),frozen_suffix_no_adapter_max_vertex_difference_mm=mm(no_op-prior),trained_nonempty_max_vertex_change_mm=mm(nonempty-prior),candidate='fresh shoulder step 8, actual frozen SAM suffix')
    # Report the same saved control and matched missing-contact fallback separately.
    matched=[]
    for p in sorted(d.glob('M13*/p*/o*/*/learned_7201_8.csv')):
        with p.open() as f:lr=[r for r in csv.DictReader(f) if r['method']=='prior_only']
        with (p.parent/'geometry.csv').open() as f:gr=[r for r in csv.DictReader(f) if r['method']=='RGBD']
        x=np.load(p.parent/'tokens.npz')['x'];assert len(lr)==len(gr)==len(x)==8
        for n,(l,g) in enumerate(zip(lr,gr)):
            assert (l['frame'],l['attempt'],l['noise_mm'])==(g['frame'],g['attempt'],g['noise_mm']);valid=x[n,0,-1]>.5;matched.append(dict(frame=l['frame'],attempt=l['attempt'],noise_mm=l['noise_mm'],uses_gate=int(valid),original_control_mm=l['untouched_mm'],same_gate_control_mm=(l if valid else g)['untouched_mm']))
    table(d/'report_7201_8/control_gate_audit.csv',matched);val=lambda k:float(np.mean([float(z[k]) for z in matched]));audit.update(control_always_decode_mm=val('original_control_mm'),control_same_touch_gate_mm=val('same_gate_control_mm'),paired_rows=len(matched));dump(d/'report_7201_8/prompt_audit.json',audit);print(audit)
if __name__=='__main__':main()
