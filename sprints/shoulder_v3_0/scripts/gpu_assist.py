"""Bounded GPU validation helper; never trains or overwrites a result."""
import fcntl,gc,os,time,sys,json,math,tempfile,statistics
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
os.environ['TP_V3_FULL']='1'
from snapshot_eval import *
from learn import ASSETS,build,suffix_forward
from touchprompt.bridge import CpuMHR
D=OUT/'full'; WORK=OUT/'gpu_acceleration';STEP=int(sys.argv[2]) if len(sys.argv)>2 else 300;WIDTH=4

def lightweight():
    torch.manual_seed(SEED);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.17);free,_=torch.cuda.mem_get_info();assert free>2900*1024**2, 'insufficient headroom before startup'
    with patch.object(torch.cuda,'is_available',return_value=False): model=build(ASSETS,'cpu').model
    body=model.head_pose.mhr;model.head_pose.mhr=torch.nn.Identity()
    for name in list(model._modules):
        if name=='backbone' or name.endswith('_hand') or name in ('hand_pe_layer','hand_cls_embed','bbox_embed'):setattr(model,name,torch.nn.Identity())
    for i in range(3):model.decoder.layers[i]=torch.nn.Identity()
    gc.collect();model.cuda();model.head_pose.mhr=CpuMHR(body);return SimpleNamespace(model=model)

def repeat_batch(a,b):
    if a is None:return None
    if torch.is_tensor(a):
        assert a.shape[0]==1;return a.expand(b,*a.shape[1:]).contiguous()
    if isinstance(a,tuple):return tuple(repeat_batch(z,b) for z in a)
    if isinstance(a,dict):return {k:repeat_batch(v,b) for k,v in a.items() if torch.is_tensor(v)}
    raise TypeError(type(a))

def eventkey(net,vec):return (net.method,vec.detach().cpu().numpy().tobytes())

def preparer(width,verify=None):
    def prepare(est,models,c,prior,scale,x,p,controls):
        plans={k:{} for k in models};results={}; pc=prior.cpu().numpy();cache={}
        for k,net in models.items():
            for n in range(8):
                e=x[n,int(k=='no_history')].reshape(1,1,-1);items=[e]
                if k in ('prompt','no_uv'):items.append(wrong_uv(e))
                if k=='prompt':
                    for mp in controls:
                        if (p,n) in mp:
                            peer,num=mp[p,n];items.append(e.new_tensor(tokens(peer)[num,0]).reshape(1,1,-1))
                for ev in items:plans[k].setdefault(eventkey(net,ev),ev)
        for name,events in plans.items():
            net=models[name]; pairs=[];aliases=[];representative=None
            for key,ev in events.items():
                if not bool(ev[...,-1].any()):results[key]=(pc,None);continue
                if name=='prior_only' and representative is not None:aliases.append((key,representative));continue
                if representative is None:representative=key
                pairs.append((key,ev))
            for off in range(0,len(pairs),width):
                chunk=pairs[off:off+width];b=len(chunk);e=torch.cat([z[1] for z in chunk]);net.observed_attention=None
                if b==1 or name=='external':
                    for key,vec in chunk:
                        net.observed_attention=None;pred=predict(est,net,c,None,prior,scale,vec);results[key]=(pred.cpu().numpy(),net.observed_attention)
                    continue
                if b not in cache:cache[b]={k:repeat_batch(c[k],b) for k in ('features','condition','batch','boundary')}
                cb=cache[b];net.context=cb['boundary'][1];out,_=suffix_forward(est.model,cb,net,e);v=((out['pred_vertices']+out['pred_cam_t'][:,None])*scale).cpu().numpy();w,count=net.observed_attention
                for i,(key,vec) in enumerate(chunk):results[key]=(v[i],(w[i:i+1],count))
            for a,b in aliases:results[a]=results[b]
        if verify is not None:
            for name,events in plans.items():
                for key,ev in events.items():
                    net=models[name];net.observed_attention=None;ref=predict(est,net,c,None,prior,scale,ev).cpu().numpy();v,att=results[key];mx=float(np.linalg.norm(v-ref,axis=1).max()*1000);verify['vertex_max_mm']=max(verify['vertex_max_mm'],mx);assert mx<=.01
                    if net.observed_attention is None:assert att is None and np.array_equal(v,pc)
                    else:
                        w,q=net.observed_attention;assert q==att[1];diff=float((w-att[0]).abs().max());verify['attention_max']=max(verify['attention_max'],diff);assert diff<1e-5
        return lambda net,ev:results[eventkey(net,ev)]
    return prepare

def equal_rows(existing,candidate):
    ref=csvrows(existing);assert len(ref)==len(candidate); maxerr=0.
    for old,new in zip(ref,candidate):
        new={k:'' if v is None else str(v) for k,v in new.items()};assert set(new)<=set(old)
        for k,a in old.items():
            b=new.get(k,'');
            if a==b:continue
            if k in ('method','attempt','donor','frame','seed','step','normal_faces','input_valid','hit','valid_command','reg_ok','side','input_member','usable','noise_mm'):raise ValueError((k,a,b))
            u,v=float(a),float(b);eps=.01 if k.endswith('_mm') else .005 if k.endswith('_deg') else .02 if k=='effective_keys' else 1e-5;assert math.isfinite(v) and abs(u-v)<=eps,(k,u,v,eps);maxerr=max(maxerr,abs(u-v))
    return maxerr

def install_new(dst,rows):
    with tempfile.NamedTemporaryFile(dir=dst.parent,prefix='.gpu_',suffix='.part',delete=False) as f:tmp=Path(f.name)
    try:
        table(tmp,rows);os.link(tmp,dst)
    finally:tmp.unlink(missing_ok=True)

class Shard:
    def __init__(self,mode):self.mode=mode;self.done=0;self.durations=[];self.errors=[];self.t0=time.monotonic();self.base=0;self.allpaths=[];self.rate_base=0.
    def accept(self,p,t,l):
        if self.mode=='test':assert t.exists() and l.exists()
        else:
            if t.exists() or l.exists():return False
            if len(self.allpaths)>0 and self.allpaths.index(p)%16==0:
                remain=sum(not (path.parent/path.name/f'learned_{SEED}_{STEP}.csv').exists() for path in self.allpaths)
                if remain<32:raise StopIteration('leaving overlap buffer to primary')
            free,_=torch.cuda.mem_get_info()
            if free<1050*1024**2:raise StopIteration('reserve primary GPU headroom')
        self.t=time.monotonic();return True
    def finish(self,p,t,l,rows,original):
        if self.mode=='test':self.errors.append(max(equal_rows(t,rows),equal_rows(l,original)))
        else:
            if t.exists() or l.exists():raise StopIteration('primary reached same frame')
            # Own private temporaries; publish both only without replacing any existing file.
            install_new(l,original);install_new(t,rows)
        self.done+=1;self.durations.append(time.monotonic()-self.t)
        if self.mode!='test' and (self.done%8==0 or self.done==1):
            total=len(list(t.parent.glob('M*.csv')));elapsed=time.monotonic()-self.t0; combined=(total-self.base)/elapsed;speed=combined/self.rate_base;save_json(WORK/'live.json',dict(step=STEP,helper_committed=self.done,all_committed=total,elapsed_s=elapsed,combined_frames_s=combined,solo_baseline_frames_s=self.rate_base,combined_speedup=speed,last_frame=tag(p),peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20));print('committed',self.done,total,round(speed,2),flush=True)
            if self.done>=24 and speed<1.05:raise StopIteration('no sustained throughput gain; yield to primary')

def run():
    global WIDTH
    mode=sys.argv[1];assert mode in ('bench','assist');WORK.mkdir(exist_ok=True);lock=(WORK/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);out=D/'audit_single_seed'/f'snapshot_{STEP}'; assert out.is_dir();files=list(out.glob('M*.csv')); ts=sorted(p.stat().st_mtime for p in files);assert len(ts)>50;rate=50/(ts[-1]-ts[-51]); manifest=WORK/f'verified_{STEP}.json';contract=D/'audit_single_seed/pair_contract.json'; paths,maps=split_and_controls(D,audit_dir=WORK);assert json.loads((WORK/'pair_contract.json').read_text())==json.loads(contract.read_text());est=lightweight()
    if mode=='bench':
        ids=sorted({p.parts[-4] for p in paths if (out/(tag(p).replace('/','_')+'.csv')).exists()});cases=[D/ids[0]/'p00/o0/static',D/ids[1]/'p00/o1/rigid15',D/ids[0]/'p01/o1/shrug'];assert len(set(cases))==3;diagnosis={}; tested=[]
        for width in (4,1):
            try:
                checks={'vertex_max_mm':0.,'attention_max':0.}; sh=Shard('test');validate_snapshot(D,est,STEP,cases[:1],maps,batch_prepare=preparer(width,checks),shard=sh);print('vertex parity',width,checks,flush=True); sh=Shard('test');validate_snapshot(D,est,STEP,cases,maps,batch_prepare=preparer(width),shard=sh);fast=sh.durations; sh=Shard('test');validate_snapshot(D,est,STEP,cases,maps,shard=sh);slow=sh.durations;ratio=sum(slow)/sum(fast);tested.append(dict(width=width,reference_s=slow,fast_s=fast,speedup=ratio));assert ratio>1.03,'no local speed gain';save_json(manifest,dict(step=STEP,width=width,checks=checks,cases=[tag(p) for p in cases],tests=tested,baseline_frames_s=rate,failed_candidate=diagnosis,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20));print(manifest.read_text(),flush=True);return
            except (AssertionError,RuntimeError,ValueError) as e:
                diagnosis[str(width)]=repr(e);print('rejected',width,repr(e),flush=True);observations.cache_clear();gc.collect();torch.cuda.empty_cache()
        raise RuntimeError('No verified faster path: '+str(diagnosis))
    cfg=json.loads(manifest.read_text());WIDTH=cfg['width'];sh=Shard('publish');sh.rate_base=cfg['baseline_frames_s'];sh.base=len(list(out.glob('M*.csv')));sh.allpaths=paths;sh.t0=time.monotonic()
    try:validate_snapshot(D,est,STEP,list(reversed(paths)),maps,batch_prepare=preparer(WIDTH),shard=sh)
    except StopIteration as e:print('yield',str(e),flush=True)
    print('helper ended; primary remains responsible for final reporting',sh.done,flush=True)
def follow():
    import subprocess
    guard=(WORK/'follow.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for step in (1000,3000,6000):
        out=D/'audit_single_seed'/f'snapshot_{step}';ready=out/'M131_p00_o1_rigid15.csv'
        while not ready.exists():
            state=json.loads((OUT/'运行状态.json').read_text());proc=Path('/proc')/str(state['pid'])/'cmdline'
            if '全量肩部训练和开发验证'!=state['stage'] or not proc.exists() or b'orchestrate.py' not in proc.read_bytes():return
            time.sleep(45)
        if (out/'learning_snapshot.csv').exists():continue
        for action in ('bench','assist'):
            with (WORK/f'{action}_{step}.log').open('a') as log:
                p=subprocess.run([sys.executable,'-B','-u',__file__,action,str(step)],stdout=log,stderr=subprocess.STDOUT)
            if p.returncode:print('helper skipped',step,action,p.returncode,flush=True);break

if __name__=='__main__':
    if sys.argv[1]=='follow':follow()
    else:run()
