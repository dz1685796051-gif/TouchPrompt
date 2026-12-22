from core import *
NAMES=['M0','NewRec','M1','M2','M3','Hits','Count'];MODES=['correct','swapped','shuffled','null'];FIELDS=['hidden_mm','endpoint_mm','angle_MAE_deg']

def data(name,seed):
    with np.load(WORK/f'pred_{name}_{seed}.npz') as z:
        labels=z['label'];base=labels[::4,:6];assert np.array_equal(labels[:,:6],np.repeat(base,4,axis=0));assert np.array_equal(labels[:,6],np.tile(np.arange(4),len(base)));return base,z['metrics'].reshape(-1,4,3).astype(float),z['info'][::4].astype(bool),z['counts'][::4]

def avg_id(base,values,keep):
    ix=np.searchsorted(VAL,base[keep,0]);sz=np.bincount(ix,minlength=20);vals=values[keep].reshape(len(ix),-1);out=np.column_stack([np.bincount(ix,weights=v,minlength=20) for v in vals.T]);return out[sz>0]/sz[sz>0,None]

def pilot():
    stats={}
    for m in NAMES:
        base,x,_,_=data(m,7201);keep=base[:,4]>0;stats[m]=[float(x[keep,0,0].mean()),float((x[keep,0,0]-x[keep,1,0]).mean())]
    assert not (RES/'shortlist.json').exists();# M2/M3 and fair ablations are retained irrespective of the pilot ranking; M1 is the direct control for marginal paired supervision.
    dump(RES/'shortlist.json',dict(pilot_correct_and_correct_minus_swapped_mm=stats,replicate=['M1','M2','M3','Hits','Count'],reason='M1/M2 isolate pair loss, M3 controls for RGB prior, Hits/Count required for fair miss test. NewRec is a one-seed diagnostic; historical M0 already has all three checkpoints.'));print(stats,flush=True)

def main():
    arows=[];lrows=[];fair=[];seedsout=[];headline={};allx={};via={};paired=[];example=None
    for m in NAMES:
        xs=[]
        for seed in ([7201] if m=='NewRec' else SEEDS):
            b,x,info,cnt=data(m,seed);assert np.isfinite(x).all();assert np.all(x[b[:,4]==0]==x[b[:,4]==0,0:1,:]);assert (cnt[:,1]>=cnt[:,0]).all();
            if example is None:example=(b,info,cnt)
            else:assert all(np.array_equal(i,j) for i,j in zip(example,(b,info,cnt)))
            xs.append(x);pos=b[:,4]>0
            for f in ['both',0,1]:
                take=pos if f=='both' else pos&(b[:,1]//4==f);y=avg_id(b,x[:,:,0],take);seedsout.append(dict(method=m,seed=seed,family=f if f=='both' else FAM[f],hidden_correct_mm=y[:,0].mean(),correct_minus_swapped_mm=(y[:,0]-y[:,1]).mean(),identities=len(y),sets_per_policy=3))
        x=np.mean(xs,axis=0);allx[m]=x;via[m]=xs;pos=b[:,4]>0; y=avg_id(b,x[:,:,0],pos);headline[m]=(y[:,0],y[:,0]-y[:,1]);
        for f in (0,1):
            for pol in (0,1):
                for n in [0,1,3,5,10]:
                    for sub,extra in [('all',np.ones(len(b),bool)),('distinguishable',info),('indistinguishable',~info),('valid_no_hit',(cnt[:,0]==0)&(cnt[:,1]>0))]:
                        mask=(b[:,1]//4==f)&(b[:,2]==pol)&(b[:,4]==n)&extra;num=int(mask.sum());base=dict(method=m,seeds=len(xs),family=FAM[f],policy=['random','distributed'][pol],attempts=n,subset=sub,states_command_sets=num,sets_per_policy=3);means=avg_id(b,x,mask).reshape(-1,4,3) if num else None
                        for mo,mode in enumerate(MODES):
                            row=dict(**base,mode=mode,identities=0 if means is None else len(means));av=dict(row);row['available']=bool(num);av['available']=bool(num)
                            if num:
                                for metric,field in enumerate(FIELDS):
                                    dest=av if metric==2 else row;v,lo,hi=scores(means[:,mo,metric]);dest.update({field:v,field+'_lo95':lo,field+'_hi95':hi})
                                delta=means[:,0,0]-means[:,mo,0];v,lo,hi=scores(delta);row.update(correct_minus_mode_mm=v,paired_low95=lo,paired_high95=hi)
                            lrows.append(row);arows.append(av)
    for l,r in [('M1','M0'),('M2','M1'),('M2','M0'),('M2','M3'),('M3','M0'),('M2','Hits'),('M2','Count'),('Count','Hits')]:
        for f in ['both',0,1]:
            for sub,extra in [('all',np.ones(len(b),bool)),('distinguishable',info),('indistinguishable',~info),('valid_no_hit',(cnt[:,0]==0)&(cnt[:,1]>0))]:
                mask=pos&extra if f=='both' else pos&extra&(b[:,1]//4==f);y=avg_id(b,allx[l][:,0,0]-allx[r][:,0,0],mask)[:,0];v,lo,hi=scores(y);paired.append(dict(left=l,right=r,family=f if f=='both' else FAM[f],subset=sub,identities=len(y),mean_diff_mm=v,lo95=lo,hi95=hi))
    for r in lrows:
        if r['method'] in ('Hits','Count','M2'):fair.append(dict(representation={'Hits':'hit_only_learned_empty','Count':'hit_plus_generic_count','M2':'hit_plus_spatial_miss'}[r['method']],**r))
    put(RES/'paired_learning_results.csv',lrows);put(RES/'angle_accuracy.csv',arows);put(RES/'fair_hit_miss_results.csv',fair);put(RES/'per_seed_results.csv',seedsout);put(RES/'matched_method_differences.csv',paired)
    lines=['# TouchPrompt V2.1：解码恢复与配对学习','', '范围：原 100 个训练、20 个开发验证身份；没有使用预留身份、官方测试或实机，没有修改 SAM 3D Body。','', '## 开发验证结果','', '|方法|正确输入隐藏 PVE mm|正确减互换 mm（身份配对 95% 区间）|','|---|---:|---:|'];
    for m,(v,d) in headline.items():
        mean,lo,hi=scores(d);lines.append(f'|{m}|{v.mean():.2f}|{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]|')
    lines+=['','正预算 1/3/5/10 等权；膝、肘、随机/分散、每策略前三套命令等权。三种子先取平均，区间以身份为单位重抽 3,000 次；探索性分层未调整多重比较。不可区分子集是“未越过观测阈值”，不是数学上完全相同。稀疏子集只对有观测的身份计算区间；空格不作零。`NewRec` 仅一个试点种子。',''];
    for r in paired:
        if r['family']=='both' and r['subset']=='all':lines.append(f"- {r['left']} − {r['right']}：{r['mean_diff_mm']:+.2f} mm [{r['lo95']:+.2f}, {r['hi95']:+.2f}]。")
    def contrast(l,r):return next(v for v in paired if (v['left'],v['right'],v['subset'],v['family'])==(l,r,'all','both'))
    pairgain=contrast('M2','M1');best=min(['M0','M1','M2','M3','Hits','Count'],key=lambda n:headline[n][0].mean());lines+=['',f'按全部正确输入的平均隐藏 PVE，三种子方法中最低为 {best}。M2 相对 M1 的边际改善'+('有身份级区间支持。' if pairgain['hi95']<0 else '未获得有利的身份级区间；不能将总收益归因于配对项。'),'', '## 训练与反事实口径','', 'M0 重用冻结的旧权重。NewRec 为双角、配对采样、只用原重建监督的控制。依据 O3 触发上游修正后，M1/M2/M3/Hits/Count 使用完全相同的解码结构：每族六个有界的共享上游角偏置（双侧髋或上臂），不改变根、形状、尺度、相机；它们是训练集工位先验，不是依据参考姿态选的测试时校正。M1 = 新解码器 + 角监督；M2 只在 M1 上加配对项。M3 保留 M1 的监督、解码器和有效读数门控，但不接收任何测距、命中或位置特征。', '', '每种训练 300 次 AdamW 更新，批量六对＝12 状态，合计 3,600 状态，与旧 V2 相同；同一种子各新方法用相同训练索引、预算和随机初始化。每对共享身份、图像查询、相机、姿态族、策略、命令套和预算，两状态使用同一组 256 个隐藏顶点。训练每策略可采 12 套。点/关节/可见保持权重 1/.5/.35，第 181 次更新起保留命中/自由空间代理 .1/.2。角度项 SmoothL1(beta=.15 rad)×.25；配对项是根相对预测 A−B 与 GT A−B 位移场 SmoothL1(beta=.02 m)×1。仅两状态的有效命中位不同或共同命中距离差 >6 mm 的配对进入此项；无这类配对时该项为零；绝对监督不关。推理不使用 GT 或区分标签。', '', '全部条件均保留每次尝试，不按是否命中筛选。互换只替换同对观测；打乱使用同另一身份、同对索引/策略/命令套、独立固定供体状态；null/零有效严格返回存储的 RGB 网格。Hits 在有有效尝试却全未命中时走学习的空集合 token；Count 每个有效 miss 使用相同 token（仅计数）；M2 保留带空间射线的 miss token。三者训练损失、调度与编码维度相同。', '', '图示为预先固定的首个开发验证身份、第一膝/肘对、状态 0，随机策略首套、十次正确输入、试点种子；不按效果挑样。图中只作各自根平移归零，无 GT 旋转对齐。注意当前姿态、相机和工位均标准化；此结果不是物理或独立验证。','', '阶段 1/2 详见 `phase12_zh.md`，解码误差与原始梯度见两张细表及 `error_decomposition.csv`。`;` 之外表中空值表示无可用观测。']; (RES/'report_zh.md').write_text('\n'.join(lines).replace('`;` 之外表中空值','表中空值')+'\n');figure();print('finished',best,flush=True)

def figure():
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    dat={m:np.load(WORK/f'visual_{m}.npz') for m in ('M0','M2','M3')};fig,ax=plt.subplots(2,5,figsize=(10,4.9),layout='constrained');
    from matplotlib.collections import PolyCollection
    for rr,k in enumerate([0,4]):
        for col,method in enumerate(['GT','RGB','M0','M2','M3']):
            z=dat.get(method,dat['M0']);v=z[f"{ {'GT':'gt','RGB':'rgb'}.get(method,'v')}_{k}"];f=z[f'faces_{k}'];tri=v[f];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);shade=np.clip(abs(normal[:,2])/(np.linalg.norm(normal,axis=-1)+1e-12),0,1)*.6+.3;order=np.argsort(-tri[:,:,2].mean(1));a=ax[rr,col];pc=PolyCollection(tri[order,:,:2],facecolors=shade[order,None]*np.array([[.42,.67,.88]]),edgecolors='none');a.add_collection(pc);a.set(xlim=(-1,1),ylim=(1.05,-1.05),aspect='equal');a.axis('off');a.set_title(f'{FAM[rr]} / {method}',fontsize=9)
    fig.savefig(RES/'qualitative_mesh_comparison.png',dpi=150);plt.close(fig)
if __name__=='__main__':pilot() if sys.argv[1]=='pilot' else main()
