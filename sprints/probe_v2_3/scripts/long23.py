from score23 import *
from analysis23 import result,subset
import train22,inspect,shutil

def run():
    # Original 6k architecture/sampler/optimizer, no search; only the selected K2 and its equal-budget RGB-only comparator.
    b,v,_,_,_=result('K2_step6000',7201);_,r,_,_,_=result('R0',7201);sel=subset(b,'knee',n=10);rr=byid(b,r[:,0,0],sel);yy=byid(b,v[:,0,0],sel);a=cint(byid(b,v[:,1,0]-v[:,0,0],sel));assert a[0]>=10 and (rr-yy).mean()/rr.mean()>=.1
    dump(OUT/'long_shortlist.json',dict(selected='K2long',comparison='K1long',selection_reason='pilot K2 six-thousand-step knee correct/swapped advantage >=10 mm, frozen-K1 reduction >=10%; K3 not additionally replicated. Same budgets and original architectures.',seeds=SEEDS,R_family_decision='separate frozen-prior experiment, not replaced by long K2'))
    target=WEIGHTS/'K2long_7201.pt';assert not target.exists();shutil.copyfile(WEIGHTS/'K2_step6000.pt',target);shutil.copyfile(TMP/'score_new_K2_step6000_7201.npz',TMP/'score_new_K2long_7201.npz');src=inspect.getsource(train22.train);src=src.replace("CK/f'{kind}_{seed}.pt'","WEIGHTS/f'{kind}long_{seed}.pt'").replace('range(300)','range(6000)').replace("put(WORK/f'train_{kind}_{seed}.csv',log)","put(TMP/f'longtrain_{kind}_{seed}.csv',log[::100]+[log[-1]])");glob=dict(globals());exec(compile(src,'long-matched-original','exec'),glob);bank=trainbank();rig=Rig();
    for seed in SEEDS:
        for m in (('K1',) if seed==7201 else ('K2','K1')):
            glob['train'](m,seed,bank,rig);one(m+'long',seed,'new',rig)
    print('long shortlist finished',flush=True)
if __name__=='__main__':run()
