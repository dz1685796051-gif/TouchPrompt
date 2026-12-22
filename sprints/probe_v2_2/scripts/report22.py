from eval22 import *
from datetime import datetime,timezone
METHODS=['RGB','K0','K1','K2','K3','K4'];LEARN=METHODS[1:5];BOOT=np.random.default_rng(22022).integers(20,size=(4000,20));

def ci(v):
    v=np.asarray(v);ix=BOOT if len(v)==20 else np.random.default_rng(22022).integers(len(v),size=(4000,len(v)));return (float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist())

def get(bench,method,seed):
    with np.load(WORK/f'eval_{bench}_{method}_{seed}.npz') as z:b=z['label'];v=z['metric'];a=z['angle']
    assert np.array_equal(b[:,6],np.tile(np.arange(4),len(b)//4));assert np.array_equal(b[:,[0,1,2,3,4,5,7]],np.repeat(b[::4,[0,1,2,3,4,5,7]],4,axis=0));return b[::4],v.reshape(-1,4,len(MET)).astype(float),a.reshape(-1,4,8)

def idavg(b,x,mask):
    ids=np.searchsorted(VAL,b[mask,0]);s=np.bincount(ids,minlength=20);d=x[mask].reshape(len(ids),-1);return np.stack([np.bincount(ids[np.isfinite(v)],weights=v[np.isfinite(v)],minlength=20)[s>0]/np.maximum(1,np.bincount(ids[np.isfinite(v)],minlength=20)[s>0]) for v in d.T],1).reshape(-1,*x.shape[1:])

def parts(b):
    for f in [-1,0,1]:
        for proto in [-1,0,1]:
            yield ('both' if f<0 else FAM[f]),('both' if proto<0 else ['A1','A2'][proto]),((b[:,1]//4==f) if f>=0 else np.ones(len(b),bool))&((b[:,1]%4//2==proto) if proto>=0 else True)

def pilot():
    methods={};lines=['# V2.2 单种子试点','', '单一训练种子 7201；对 20 个开发验证身份及两协议、两策略、三套命令、四档预算等权。几何误差单位 mm。','', '|家族|模型|正确 PVE|正确−互换|父朝向误差 °|','|---|---|---:|---:|---:|'];records=[]
    for m in LEARN:
        b,v,_=get('v22',m,7201);methods[m]=v
        for f in [0,1]:
            y=idavg(b,v,b[:,1]//4==f);records.append(dict(method=m,family=FAM[f],pve_mm=y[:,0,0].mean(),correct_minus_swapped_mm=(y[:,0,0]-y[:,1,0]).mean(),parent_deg=y[:,0,4].mean()));r=records[-1];lines.append(f"|{FAM[f]}|{m}|{r['pve_mm']:.2f}|{r['correct_minus_swapped_mm']:+.2f}|{r['parent_deg']:.2f}|")
    for f in [0,1]:
        mask=b[:,1]//4==f; d=idavg(b,methods['K2'][:,0,0]-methods['K0'][:,0,0],mask);c=ci(d);lines.append(f"{FAM[f]}：条件上游 K2 − 共享上游 K0 的 PVE {c[0]:+.2f} [{c[1]:+.2f},{c[2]:+.2f}] mm。")
    (RES/'pilot_zh.md').write_text('\n'.join(lines)+'\n');put(RES/'pilot_results.csv',records);dump(RES/'shortlist.json',dict(learned=LEARN,rationale='K0/K1 are matched controls; both conditional heads retained to estimate marginal paired supervision across seeds. No tuning.',decision='Prefer K3 only if its paired upper 95% bound versus K2 for correct PVE < 0, neither family worsens >10 mm, and candidate beats K1 with upper bound <0. Otherwise prefer K2 if it beats K1, then K0 or K1 by PVE.'));print('\n'.join(lines),flush=True)

def final():
    flat=[];primary=[];counter=[];up=[];seedrows=[];comparisons=[];figsel=[];training=[];param_count={m:sum(p.numel() for p in Chain(m).parameters()) for m in LEARN};head={}
    for m in LEARN:
        for seed in SEEDS:
            r=rows(WORK/f'train_{m}_{seed}.csv');training.append(dict(method=m,seed=seed,updates=len(r),states=len(r)*12,**{k:float(np.mean([float(q[k]) for q in r])) for k in list(r[0])[3:]}))
    put(RES/'training_scales_gradients.csv',training)
    for bench in ('v22','compat'):
        pred={}; angles={};meta=None
        for m in METHODS:
            seeds=SEEDS if m in LEARN else (0,);vv=[];aa=[]
            for seed in seeds:
                b,v,a=get(bench,m,seed);assert np.isfinite(v).all(), 'nonfinite or empty evaluation region';assert meta is None or np.array_equal(meta,b);meta=b;vv.append(v);aa.append(a)
                for fam,proto,mask in parts(b):
                    if bench=='compat' and proto!='both':continue
                    y=idavg(b,v,mask);seedrows.append(dict(benchmark=bench,method=m,seed=seed,family=fam,protocol=proto,correct_hidden_mm=y[:,0,0].mean(),correct_minus_swapped_mm=(y[:,0,0]-y[:,1,0]).mean(),correct_minus_shuffled_mm=(y[:,0,0]-y[:,2,0]).mean(),parent_deg=y[:,0,4].mean()))
            v=np.mean(vv,0);a=np.mean([np.linalg.norm(z[:,0,:6]-z[:,1,:6],axis=1) for z in aa],0);pred[m]=v;angles[m]=a
            for fam,proto,mm in parts(b):
                if bench=='compat' and proto!='both':continue
                for subset,sub in [('all',np.ones(len(b),bool)),('distinguishable',b[:,7]>0),('indistinguishable',b[:,7]==0)]:
                    mask=mm&sub
                    if not mask.any():continue
                    y=idavg(b,v,mask);info=ci(idavg(b,a,mask));r=dict(benchmark=bench,family=fam,protocol=proto,subset=subset,method=m,training_seeds=len(seeds) if m in LEARN else 0,identities=len(y),observations=int(mask.sum()),correct_minus_swapped_upstream_L2_rad=info[0]);
                    for nm,mode in enumerate(MODES):
                        vr=dict(**r,mode=mode)
                        for metric,n in enumerate(MET):vr[n],vr[n+'_lo95'],vr[n+'_hi95']=ci(y[:,nm,metric]);
                        primary.append(vr)
                    for mo in [1,2,3]:
                        v1,lo,hi=ci(y[:,0,0]-y[:,mo,0]);counter.append(dict(**r,policy='both',budget='positive',comparison='correct_minus_'+MODES[mo],diff_mm=v1,lo95=lo,hi95=hi))
                    if fam=='both' or proto=='both' and bench=='v22':continue
                    for pol in (0,1):
                        for n in (1,3,5,10):
                            sel=mask&(b[:,3]==pol)&(b[:,5]==n)
                            if not sel.any():continue
                            y=idavg(b,v,sel);rr=dict(**r);rr.update(identities=len(y),observations=int(sel.sum()),policy=['random','distributed'][pol],budget=n,correct_minus_swapped_upstream_L2_rad=float(idavg(b,a,sel).mean()))
                            for mo,mode in enumerate(MODES):
                                vr=dict(**rr,mode=mode);vr.update(dict(zip(MET,y[:,mo].mean(0))));vr['hidden_lo95'],vr['hidden_hi95']=ci(y[:,mo,0])[1:];flat.append(vr);vm,lo,hi=ci(y[:,mo,4]);up.append(dict(**rr,mode=mode,orientation_deg=vm,lo95=lo,hi95=hi))
                            for mo in [1,2,3]:
                                v1,lo,hi=ci(y[:,0,0]-y[:,mo,0]);counter.append(dict(**rr,comparison='correct_minus_'+MODES[mo],diff_mm=v1,lo95=lo,hi95=hi))
        assert all(np.max(abs(v[:,3,:]-pred['RGB'][:,3,:]))<.003 for v in pred.values());assert np.max(abs(pred['K1'][:,0]-pred['K1'][:,1]))<.003
        for fam,prot,mask in parts(b):
            if bench=='compat' and prot!='both':continue
            for l,r in [('K2','K0'),('K2','K1'),('K3','K1'),('K3','K2'),('K0','K1'),('K2','K4')]:
                v=idavg(b,pred[l][:,0]-pred[r][:,0],mask);record=dict(benchmark=bench,family=fam,protocol=prot,left=l,right=r,identities=len(v));
                for idx,key in enumerate(MET):record[key],record[key+'_lo95'],record[key+'_hi95']=ci(v[:,idx]);
                comparisons.append(record)
        if bench=='v22':head={m:float(idavg(b,v[:,0,0],np.ones(len(b),bool)).mean()) for m,v in pred.items()}
    put(RES/'kinematic_chain_results.csv',flat);put(RES/'primary_results.csv',primary);put(RES/'upstream_orientation_error.csv',up);put(RES/'matched_geometry_baseline.csv',[r for r in primary+flat if r['method']=='K4']);put(RES/'counterfactual_results.csv',counter);put(RES/'per_seed_results.csv',seedrows);put(RES/'identity_paired_contrasts.csv',comparisons)
    def comp(l,r,f='both'):return next(row for row in comparisons if (row['benchmark'],row['family'],row['protocol'],row['left'],row['right'])==('v22',f,'both',l,r))
    c3=comp('K3','K2');use3=c3['hidden_root_mm_hi95']<0 and max(comp('K3','K2',f)['hidden_root_mm'] for f in FAM)<=10 and comp('K3','K1')['hidden_root_mm_hi95']<0;best='K3' if use3 else ('K2' if comp('K2','K1')['hidden_root_mm_hi95']<0 else min(['K0','K1'],key=head.get));dump(RES/'decision.json',dict(recommended=best,head=head,base='f6d4fca59b0e',parameters=param_count,validation_identities=20,reserved_evaluated=False,official_test=False));visual(best);report(best,primary,comparisons,training);print('complete',best,head,flush=True)

def visual(best):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    rig=Rig();mods={m:get('v22',m,7201 if m in LEARN else 0) for m in METHODS};b,v,_=mods[best];cases=[];manifest=[]
    # Rank state meshes by the shortlisted model's correct PVE at one fixed deployable prefix, not by RGB or probe advantage.
    for f in (0,1):
        ix=np.where((b[:,1]//4==f)&(b[:,3]==0)&(b[:,4]==0)&(b[:,5]==10))[0];order=ix[np.argsort(v[ix,0,0],kind='stable')];
        for title,idx in [('fixed',ix[0]),('median',order[len(order)//2]),('worst',order[-1])]:cases.append((f,title,idx));manifest.append(dict(family=FAM[f],selection=title,identity=b[idx,0],pair=b[idx,1],state=b[idx,2],selected_by=best,pve_mm=v[idx,0,0]));
    put(RES/'figure_case_selection.csv',manifest);fig,axes=plt.subplots(18,7,figsize=(12,30));fig.subplots_adjust(left=.1,right=.99,bottom=.01,top=.983,wspace=.01,hspace=.05);lims=[(-1.22,1.22)]*2
    for c,(f,lab,ix) in enumerate(cases):
        i,k,st,pol,cs,n,_,_=b[ix];d=load(int(i),'data');r=load(int(i),'rgb');face=d['F'];gv=d[f'p{k}_v'][st];gj=d[f'p{k}_j'][st];meshes=[gv-gj[1]]
        for m in METHODS:
            a=mods[m][2][ix,0];p=r['p'].copy();p[IDX[f]]=a
            with torch.no_grad():vv,jj,_=rig(T(r['s'][None]),T(p[None]),T(r['t0'][None]));meshes.append((r['v'] if np.array_equal(p,r['p']) else A(vv)[0])-A(jj)[0,1])
        for view,(xx,yy,dep) in enumerate([(0,1,2),(2,1,0),(0,2,1)]):
            for col,(name,mesh) in enumerate(zip(['GT']+METHODS,meshes)):
                tris=mesh[face];normal=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]);shade=.27+.69*abs(normal[:,dep])/(np.linalg.norm(normal,axis=1)+1e-10);ord=np.argsort(-tris[:,:,dep].mean(1));ax=axes[c*3+view,col];ax.add_collection(PolyCollection(tris[ord][:,:,[xx,yy]],edgecolors='none',facecolors=shade[ord,None]*[[.42,.68,.88]],rasterized=True));ax.set(xlim=lims[0],ylim=lims[1][::-1],aspect='equal',xticks=[],yticks=[]);[s.set_visible(False) for s in ax.spines.values()];
                if c==0 and view==0:ax.set_title(name)
                if col==0:ax.set_ylabel(FAM[f]+' '+lab+'\n'+['front','side','top'][view],rotation=0,ha='right',va='center',fontsize=7)
    fig.savefig(RES/'qualitative_comparison.png',dpi=110);plt.close(fig)

def report(best,primary,comparisons,training):
    def row(bench,m,f='both',proto='both',mode='correct',sub='all'):
        return next(r for r in primary if (r['benchmark'],r['method'],r['family'],r['protocol'],r['mode'],r['subset'])==(bench,m,f,proto,mode,sub))
    def contrast(l,r,f='both',prot='both'):
        return next(v for v in comparisons if (v['benchmark'],v['left'],v['right'],v['family'],v['protocol'])==('v22',l,r,f,prot))
    lines=['# TouchPrompt V2.2：观测条件下的局部运动链修正','',f'**建议：{best}，仅限下一阶段开发验证，不用于部署。** 基线 f6d4fca59b0e；新条件未重新做旧 oracle，未使用预留身份、正式测试或实机。','', '## 主要结果：全尝试，三套命令','', '|方法|膝 PVE mm|肘 PVE mm|总体 PVE mm|未触碰 PVE mm|膝/肘父朝向 °|','|---|---:|---:|---:|---:|---:|'];
    for m in METHODS:
        k,e=[row('v22',m,f) for f in FAM];r=row('v22',m);lines.append(f"|{m}|{k['hidden_root_mm']:.2f}|{e['hidden_root_mm']:.2f}|{r['hidden_root_mm']:.2f}|{r['untouched_hidden_mm']:.2f}|{k['parent_orientation_deg']:.2f}/{e['parent_orientation_deg']:.2f}|")
    lines+=['','以身份为抽样单位，先平均三个训练种子和同身份的全部平衡观测，再做 4,000 次配对 bootstrap。几何基线无训练种子。正预算包含 1、3、5、10；随机/分散等权，A1/A2 等权。报告正确减对照，负值表示正确更好。']
    for f in FAM:
        for l,r in [('K2','K0'),('K2','K1'),('K3','K2')]:
            a=contrast(l,r,f);lines.append(f"- {f}，{l}−{r} 正确 PVE {a['hidden_root_mm']:+.2f} [{a['hidden_root_mm_lo95']:+.2f},{a['hidden_root_mm_hi95']:+.2f}] mm；父朝向差 {a['parent_orientation_deg']:+.2f}°。")
        r=row('v22',best,f);sw=row('v22',best,f,mode='swapped');sh=row('v22',best,f,mode='shuffled');lines.append(f"- {f}，{best} 的正确/互换/打乱 PVE {r['hidden_root_mm']:.2f}/{sw['hidden_root_mm']:.2f}/{sh['hidden_root_mm']:.2f} mm；可见区降级 {r['visible_degradation_mm']:+.2f} mm，相机坐标隐藏误差 {r['camera_hidden_mm']:.2f} mm，端点 {r['endpoint_mm']:.2f} mm，屈曲角 MAE {r['angle_MAE_deg']:.2f}°。")
    lines+=['','## 上游辨识与兼容性',''];
    for f in FAM:
        r=row('v22',best,f,'A2');old=row('compat',best,f);lines.append(f"- {f}：A2 父朝向 {r['parent_orientation_deg']:.2f}°；正确/互换的上游输出六维 L2 差 {r['correct_minus_swapped_upstream_L2_rad']:.3f} rad（响应不等于准确）。V2.1 原始库兼容评估 PVE {old['hidden_root_mm']:.2f} mm，父朝向 {old['parent_orientation_deg']:.2f}°（每策略仅首套命令，不与新版混合）。")
    a=contrast('K2','K0','elbow','A2');lines+=['',f"肩部六通道的测得效果：A2 上 K2−K0 肘 PVE {a['hidden_root_mm']:+.2f} [{a['hidden_root_mm_lo95']:+.2f},{a['hidden_root_mm_hi95']:+.2f}] mm；朝向差 {a['parent_orientation_deg']:+.2f} [{a['parent_orientation_deg_lo95']:+.2f},{a['parent_orientation_deg_hi95']:+.2f}]°。该对照检验六通道在此观测和冻结父链下的效用，不能证明所有肩姿态可恢复。本轮没有加锁骨或脊柱。",'', '## 实验口径','', '100 训练、20 开发验证身份；每身份每族有 2 对 A1、2 对 A2。连续采样包含小幅、双侧同向及不限定交换的非对称组合。A1 上游完全相同；A2 六个上游分量和两个弯曲量共同变化。只保留隐藏位移 >20 mm 且可见泄漏筛查通过的配对，小角度样本因此不代表全部微动。960 对通过，1 个候选失败后另取；可见 RGB、面、深度、顶点最大差均为零。同一身份图像与 V2.1 缓存逐字节一致，复用原冻结 SAM 查询。命令为预先生成的非预知真值的工作空间随机/分散命令，没有使用 oracle 指令。', '', '上游窗口：相对统一生成器基姿态 twist ±.36、ry ±.28、rz ±.38 rad，左右独立，再与模型逐槽限位向内 .025 rad 的交集取样。始终使用许可 MHR 对应的两侧髋 twist/ry/rz 或肩 twist/ry/rz；这些是模型局部轴，不把 ry/rz 误报为纯解剖欧拉角。两种姿态各三轴 FK 中心差分给出可生成旋转、屈伸和外展的满秩基，符号/耦合依侧和姿态而变，见 fk_conventions.csv。范围是保守模型窗口，非临床关节范围证明。', '', '四个训练模型共有冻结视觉特征、残差注意力拓扑、8 维参数、每步 6 配对/12 状态、300 次 AdamW（lr .0008），种子 7201/7202/7203，采样完全匹配。K0 的六角由家族共享常数产生；K1 只读 RGB，保留相同有效尝试门；K2/K3 六角和双侧弯曲量都按观测预测。末端按资产限位用 tanh，RGB 锚点先缩入区间，输出没有硬截断；无有效读数直接返回原参数及存储的 RGB 网格。模型均没有平移头。K0/K1 保留未启用模块，登记总参数相同并不等于有效容量相同。', '', '绝对监督：隐藏根相对顶点 1、端点 .5、可见保持 .35（米），目标屈曲 SmoothL1（beta=.15 rad）×.25、双侧父绝对朝向 chordal loss（旋转矩阵平方 Frobenius/4）×.2；有效命中最近表面采样残差 ×.10、自由空间代理 ×.20。K3 再加配对根相对位移 SmoothL1（beta=.02 m）×1，使用同一组 256 隐藏点；仅两状态在共同有效的指令中命中位不同或共同命中测距差 >6 mm 时启用，无可区分信号不强迫模型区分。标签和参考朝向从不输入推理。分损失量级/头梯度见 training_scales_gradients.csv。', '', 'K4：同样的冻结 RGB 初值、指令和测距，使用有效命中终点到 2,048 个固定预测表面采样顶点的最近距离（30 mm Huber）+ .025 × 相对初始八角的均方偏移；12 步 Adam，含原始 RGB 候选，无命中直接用 RGB。无网格 GT 对应、预知参考选点、测试时 GT 对齐或相机平移。是稀疏近似几何基线，不是最优曲面拟合。','', '所有反事实沿用目标正确命中定义的 50 mm 未触碰掩码，而不是根据替换的观测改变评分区域；隐区 PVE、端点和可见为各自减根后误差，朝向报 FK 旋转测地角；相机坐标顶点误差不对齐。RGB-only 可用性门在有效尝试缺失时也会影响打乱结果。主要对照不剔除未命中或不可区分样本；分组表同时给出身份数与条数，区间为探索性而非多重比较校正。','', '图：分别取膝、肘预先固定的首个样本；中位和最差按推荐模型试点种子、随机首套、十次正确探测的 PVE 预先规定规则选择。每例相同尺度的前、侧、上视，GT/RGB/K0/K1/K2/K3/K4，全图仅作根平移居中。所列模型结果不能外推至独立场景、真实噪声或物理安全性。']
    (RES/'report_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':pilot() if sys.argv[1]=='pilot' else final()
