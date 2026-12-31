from base05 import *
from vision04 import bootstrap

def main():
    torch=bootstrap();sys.path.insert(0,str(W/'touchprompt_v2_2'));from train22 import Chain,Rig
    rig=Rig();nets={};lock=json.loads((S1/'local_evidence/ideal_lock.json').read_text());rs=[];bank=make_eventbank();T=lambda a:torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device='cuda')
    for name in ('K1','K2'):
        for seed in SEEDS:
            f=W/f'touchprompt_v2_3/checkpoints/{name}long_{seed}.pt';assert sha(f)==lock[f.name];m=Chain(name).cuda().eval();m.load_state_dict(torch.load(f,weights_only=True));nets[name+'long',seed]=m
    for i in range(130,150):
        z=np.load(E4/f'M{i}/scene.npz');g=z['truth'];d=case(i)
        for lv in ('V0','V1'):
            for s in (0,1):
                fr=np.load(d/f'{lv}_s{s}_features_masks.npz');aa=np.load(E4/f'M{i}/{lv}_s{s}.npz');vis=T(fr['q']);p,sh,tr=(T(aa[k][None]) for k in ['pose','shape','t0']);shift=aa['shift'];
                for geom in ('ray','capsule'):
                    for cond in ('pure_command','pure_hit_valid'):
                        xx=[]
                        for n in budgets:
                            x=bank[i,lv,geom][s].copy();x[:,:3]-=shift
                            if cond=='pure_command':x[:,7]=x[:,6];x[:,8:]=[0,1]
                            else:x[:,:7]=[0,0,1.7,0,0,1,2.8];x[:,7]=np.where(x[:,9],np.where(x[:,8],1.4,2.8),0)
                            x[n:]=0;xx.append(x)
                        for (name,seed),net in nets.items():
                            N=len(xx);pp=net(vis.expand(N,-1),T(np.stack(xx)),torch.zeros(N,device='cuda',dtype=torch.long),p.expand(N,-1),rig)[0];y=rig(sh.expand(N,-1),pp,tr.expand(N,-1))[0].detach().cpu().numpy()+shift;err=np.linalg.norm(y-g[s],axis=2)*1000
                            for k,n in enumerate(budgets):rs.append(dict(identity=f'M{i}',state=s,level=lv,geometry=geom,method=name,seed=seed,budget=n,condition=cond,**{f'{field}_mm':err[k,fr[field]].mean() if len(fr[field]) else '' for field in ['all','visible','hidden','external_hidden','task','uncontacted']}))
    write(O/'ideal_supplement_controls.csv',rs);print('supplement rows',len(rs))
if __name__=='__main__':main()
