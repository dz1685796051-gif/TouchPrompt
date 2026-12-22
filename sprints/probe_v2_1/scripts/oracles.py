from core import *
from scipy.spatial.transform import Rotation as Rot

def orientation(q,ext=None):
    a=np.diag([1.,-1.,-1.])@Rot.from_quat(q.reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3);return a if ext is None else ext@a

def geod(a,b):return np.rad2deg(np.arccos(np.clip((np.trace(a.swapaxes(-1,-2)@b,axis1=-2,axis2=-1)-1)/2,-1,1)))

def optimize(rig,s,p,t,ids,gt,hidden,valid,starts):
    best=torch.full((len(p),),float('inf'),device=p.device);angles=starts[0].clone();batch=torch.arange(len(p),device=p.device)[:,None]
    for start in starts:
        a=start.clone().clamp(-.05,2.75).requires_grad_();opt=torch.optim.Adam([a],lr=.075)
        for step in range(70):
            v,j,_=rig(s,scatter(p,ids,a),t);diff=v[batch,hidden]-j[:,1:2]-gt;loss=(diff.norm(dim=-1)*valid).sum(1)/valid.sum(1);keep=loss.detach()<best;angles=torch.where(keep[:,None],a.detach(),angles);best=torch.minimum(best,loss.detach());opt.zero_grad();loss.sum().backward();opt.step()
            with torch.no_grad():a.clamp_(-.05,2.75)
            if step in (40,55):opt.param_groups[0]['lr']*=.3
    return angles

def main():
    rig=Rig();m=rig.m;pn=list(m.get_parameter_names());jn=list(m.get_joint_names());parents=m.character_torch.skeleton.joint_parents.tolist();assert [[pn[k] for k in idx] for idx in IDX]==[['r_knee_bend','l_knee_bend'],['r_elbow_bend','l_elbow_bend']];assert [[jn[k] for k in idx] for idx in PAR+END]==[['r_upleg','l_upleg'],['r_uparm','l_uparm'],['r_foot','l_foot'],['r_wrist','l_wrist']];assert jn[1]=='root'; assert all(parents[c]==p for c,p in [(19,18),(3,2),(40,39),(76,75)])
    with np.load(BASE) as z:base=tensor(z['pose']);base_R=z['rot'];base_t=z['cam']
    nets={s:model(s) for s in SEEDS}; rows=[];dec=[];grad=[];replay_v=replay_j=rgb_diff=0.;sens=[];rg=[]
    for i in VAL:
        d,r=read(i); assert np.allclose(d['rot'],base_R) and np.allclose(d['cam'],base_t); assert np.allclose(base_R.T@base_R,np.eye(3),atol=1e-6) and np.linalg.det(base_R)>.99999
        B=16; fam=np.repeat([0,1],8); fi=tensor(fam);ids=tensor(np.array(IDX)[fam]);q=tensor(r['q']).expand(B,-1);s=tensor(r['s']).expand(B,-1);p=tensor(r['p']).expand(B,-1);t=tensor(r['t0']).expand(B,-1);ang=tensor(np.concatenate([d[f'p{k}_angle'] for k in range(8)]));pg=scatter(base.expand_as(p),ids,ang);ss=tensor(d['shape']).expand_as(s);vg=np.concatenate([d[f'p{k}_v'] for k in range(8)]);jg=np.concatenate([d[f'p{k}_j'] for k in range(8)]);R=tensor(d['rot'].astype('f'));TT=tensor(d['cam'].astype('f')).expand_as(t);hidden=[d[f'p{k//2}_hidden'] for k in range(B)];nh=max(map(len,hidden));ih=tensor(np.stack([np.resize(h,nh) for h in hidden]));val=tensor(np.arange(nh)[None,:]<np.array(list(map(len,hidden)))[:,None]);bi=tensor(np.arange(B))[:,None]; gt=(tensor(vg)[bi,ih]-tensor(jg)[:,1:2]);
        with torch.no_grad():v5,j5,q5=rig(ss,pg,TT,R);v0,j0,q0=rig(s,p,t)
        replay_v=max(replay_v,float(np.max(abs(arr(v5)-vg))));replay_j=max(replay_j,float(np.max(abs(arr(j5)-jg))));rgb_diff=max(rgb_diff,float(np.max(abs(arr(v0)-r['v']))));assert max(replay_v,replay_j,rgb_diff)<2e-5,'GT/RGB replay: stop'
        GG=orientation(arr(q5),base_R);G0=orientation(arr(q0));prev=p.gather(1,ids); p4=p.clone()
        for n,f in enumerate(fam):p4[n,CHAINS[f]]=pg[n,CHAINS[f]]
        o3=optimize(rig,s,p,t,ids,gt,ih,val,[ang,prev]); assert torch.isfinite(o3).all(); modes={};
        with torch.no_grad():
            for name,pr in [('O0',p),('O2',scatter(p,ids,ang)),('O3',scatter(p,ids,o3)),('O4',p4)]:
                vv,jj,qq=rig(s,pr,t);modes[name]=[(arr(vv),arr(jj),orientation(arr(qq)),arr(pr.gather(1,ids)))];
            modes['O5']=[(arr(v5),arr(j5),GG,arr(ang))];modes['O1']=[]
            # Positive angle perturbation must affect its ipsilateral endpoint, not its counterpart.
            for side in (0,1):
                shifted=ang.clone();shifted[:,side]+=.05;_,test,_=rig(ss,scatter(pg,ids,shifted),TT,R);motion=arr((test-j5).norm(dim=-1));e=np.array(END)[fam];ips=motion[np.arange(B),e[:,side]];opp=motion[np.arange(B),e[:,1-side]];assert ips.min()>.001 and opp.max()<1e-5;sens.append([float(ips.min()),float(opp.max())])
        for pol in (0,1):
            x=tensor(np.concatenate([d[f'p{k}_obs'][:,pol,0] for k in range(8)]));
            for seed,net in nets.items():
                capture=[];handle=net.dec[-1].register_forward_hook(lambda mod,args,out:capture.append(out));delta=net(q,x,fi);handle.remove();logit=capture[0];pre=prev+delta;post=pre.clamp(-.05,2.75);vv,jj,qq=rig(s,scatter(p,ids,post),t);loss=((vv[bi,ih]-jj[:,1:2]-gt).norm(dim=-1)*val).sum(1)/val.sum(1);gpost,gpre,glog=torch.autograd.grad(loss.sum(),(post,pre,logit));vs=arr(vv);js=arr(jj);aa=arr(post);modes['O1'].append((vs,js,orientation(arr(qq)),aa));
                for n,f in enumerate(fam):
                    h=hidden[n];other=n^1
                    for lr in (0,1):
                        grad.append(dict(identity=i,family=FAM[f],pair=n//2,state=n%2,seed=seed,policy=['random','distributed'][pol],budget=10,set=0,side=['right','left'][lr],initial_rad=prev[n,lr].item(),raw_logit=logit[n,lr].item(),tanh_saturated=int(abs(logit[n,lr].tanh().item())>.95),pre_rad=pre[n,lr].item(),post_rad=aa[n,lr],clamped=int(pre[n,lr]<-.05 or pre[n,lr]>2.75),abs_grad_post_m_per_rad=abs(gpost[n,lr].item()),abs_grad_pre=abs(gpre[n,lr].item()),abs_grad_logit=abs(glog[n,lr].item()),correct_minus_swapped_rad=aa[n,lr]-aa[other,lr],mesh_motion_mm=np.linalg.norm(vs[n,h]-vs[other,h],axis=1).mean()*1000))
        for n,f in enumerate(fam):
            h=hidden[n];par=np.array(PAR[f]);ep=np.array(END[f]);other=n^1; # fixed bilateral labels using pair-mean distance to GT parent-endpoint segments
            def distance(l):
                out=0
                for z in [n,other]:
                    v=vg[z,h]-jg[z,par[l]];seg=jg[z,ep[l]]-jg[z,par[l]];u=np.clip(v@seg/(seg@seg),0,1);out+=np.linalg.norm(v-u[:,None]*seg,axis=1)
                return out
            host=par[(distance(1)<distance(0)).astype(int)];root=1;norm=lambda v:np.linalg.norm(v,axis=-1).mean()*1000
            dec.append(dict(identity=i,family=FAM[f],pair=n//2,state=n%2,gen_rotation_deg=float(Rot.from_matrix(base_R).magnitude()*180/np.pi),initial_root_error_deg=geod(G0[n,root],GG[n,root]),right_parent_error_deg=geod(G0[n,par[0]],GG[n,par[0]]),left_parent_error_deg=geod(G0[n,par[1]],GG[n,par[1]]),shape_coefficient_RMS=float(np.sqrt(np.mean((r['s']-d['shape'])**2))),scale_parameter_RMS=float((p[n,136:]-pg[n,136:]).square().mean().sqrt()),gt_vertex_max_m=replay_v,gt_joint_max_m=replay_j,initial_root_orientation_xyzw=json.dumps(Rot.from_matrix(G0[n,1]).as_quat().tolist()),gt_root_orientation_xyzw=json.dumps(Rot.from_matrix(GG[n,1]).as_quat().tolist())))
            for name,variants in modes.items():
                vals=[]
                for V,J,G,A in variants:
                    vr=V[n,h]-J[n,root];gr=vg[n,h]-jg[n,root];vp=V[n,h]-J[n,host];gp=vg[n,h]-jg[n,host];loc=lambda u,Q:np.einsum('ni,nij->nj',u,Q);vals.append([norm(vr-gr),norm(vr@G[n,root]-gr@GG[n,root]),norm(vp-gp),norm(loc(vp,G[n,host])-loc(gp,GG[n,host])),norm(J[n,ep]-J[n,root]-(jg[n,ep]-jg[n,root])),np.rad2deg(abs(A[n]-arr(ang[n]))).mean(),norm(V[n,h]-vg[n,h])]);
                rows.append(dict(identity=i,family=FAM[f],pair=n//2,state=n%2,oracle=name,**dict(zip(['hidden_root_mm','root_rotation_aligned_mm','parent_relative_mm','parent_frame_mm','endpoint_root_mm','angle_MAE_deg','camera_hidden_mm'],np.mean(vals,0)))))
        print('oracle and gradients',i,flush=True)
    put(RES/'decoder_oracle.csv',rows);put(RES/'error_decomposition.csv',dec);put(RES/'gradient_saturation.csv',grad)
    tab={f:{m:float(np.mean([r['hidden_root_mm'] for r in rows if r['family']==f and r['oracle']==m])) for m in modes} for f in FAM}; gate=dict(gt_max_vertex_m=replay_v,gt_max_joint_m=replay_j,rgb_max_vertex_m=rgb_diff,minimum_ipsilateral_motion_m=min(x[0] for x in sens),maximum_contralateral_motion_m=max(x[1] for x in sens),base_rotation=base_R.tolist(),gt_replay_passed=True,root_mm=tab,upstream=any(tab[f]['O3']>100 and tab[f]['O3']>.5*tab[f]['O1'] for f in FAM));dump(RES/'correctness_gate.json',gate);print(json.dumps(gate),flush=True)
if __name__=='__main__':main()
