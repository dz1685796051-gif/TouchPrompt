from base23 import *

def draw(name):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from analysis23 import result
    rig=Rig();b,v,a,g,_=result(name,7201);_,_,pr,_,_=result('R0',7201);fig,axs=plt.subplots(4,4,figsize=(8,8),layout='constrained');manifest=[]
    for rr,k in enumerate((0,2,4,6)):
        i=VAL[0];ids=np.flatnonzero((b[:,0]==i)&(b[:,1]==k)&(b[:,2]==0)&(b[:,3]==0)&(b[:,4]==0)&(b[:,5]==10));assert len(ids)==1;ix=ids[0];d=load(i,'data');r=load(i,'rgb');f=k//4;tag=f'p{k}_';face=d['F'];meshes=[d[tag+'v'][0]-d[tag+'j'][0,1]]
        for angles in (pr[ix,0],a[ix,0],a[ix,1]):
            p=r['p'].copy();p[IDX[f]]=angles
            with torch.no_grad():vv,jj,_=rig(T(r['s'][None]),T(p[None]),T(r['t0'][None]));meshes.append(A(vv)[0]-A(jj)[0,1]);
        for col,mesh in enumerate(meshes):
            ax=axs[rr,col];tri=mesh[face];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);shade=.27+.7*abs(normal[:,2])/(np.linalg.norm(normal,axis=-1)+1e-10);order=np.argsort(-tri[:,:,2].mean(1));ax.add_collection(PolyCollection(tri[order,:,:2],edgecolors='none',facecolors=shade[order,None]*[[.43,.67,.88]]));ax.set(xlim=(-1.05,1.05),ylim=(1.05,-1.05),aspect='equal',xticks=[],yticks=[]);[s.set_visible(False) for s in ax.spines.values()];
            if rr==0:ax.set_title(['GT','K1 prior',name+' correct',name+' swapped'][col]);
            if col==0:ax.set_ylabel(FAM[f]+' / '+['A1','A2'][k%4//2]);
        manifest.append(dict(method=name,seed=7201,family=FAM[f],protocol=['A1','A2'][k%4//2],correct_mm=v[ix,0,0],swapped_mm=v[ix,1,0],distinguishable=int(b[ix,7])))
    fig.savefig(OUT/'qualitative_comparison.png',dpi=150);plt.close(fig);put(OUT/'figure_cases.csv',manifest)

def write_report(lock,GO,name,short):
    fmt=lambda v:f'{float(v):.2f}';cross=rows(OUT/'cross_evaluation.csv');lear=rows(OUT/'probe_learnability.csv');conv=rows(OUT/'training_convergence.csv');diag=rows(OUT/'geometry_gradient_diagnostics.csv');lines=['# TouchPrompt V2.3：恢复样本特异探测信息','', '结论：'+('GO（仅膝部开发证据；建议聚焦膝部论文，不能宣称全身或物理验证）' if GO['knee'] and not GO['elbow'] else ('GO（仅通过门槛的开发任务，非部署）' if any(GO.values()) else 'NO-GO（当前方法未达到项目门槛；不建议按现有证据宣称恢复了目标姿态）'))+'。通关方法：膝 '+(', '.join(GO['knee']) or '无')+'；肘 '+(', '.join(GO['elbow']) or '无')+'。','', '## 主比较：十次尝试，所有尝试纳入','', '|模型|种子数|姿态族|正确 PVE mm|相对冻结 K1 降幅|互换−正确 mm（身份 95% 区间）|可见区相对 K1 mm|','|---|---:|---|---:|---:|---:|---:|'];
    for m in ('RGB','R0','R1','R2','R3','R4','R5'):
        for f in FAM:
            r=lock[m][f,10];lines.append(f"|{m}|{r['seeds']}|{f}|{r['correct_mm']:.2f}|{r['pct_gain']:.2f}%|{r['swapped_adv_mm']:.2f} [{r['adv_lo95']:.2f}, {r['adv_hi95']:.2f}]|{r['visible_minus_K1_mm']:+.3f}|")
    lines+=['','R0 为无条件冻结 K1 先验，绝非旧实现的“无有效读数退回 RGB”。在零有效尝试时 R1–R5 严格等于其对应种子的 K1；RGB 是另列的旧式退回参考。未入围的方法只报告试点，不能将其与多种子方法看作完全匹配。比较 K1 改善时只使用相同种子的 K1。', '', '## 旧/新数据 × 已训练模型','', '|模型|数据|膝正确 PVE / 互换优势 mm|肘正确 PVE / 互换优势 mm|','|---|---|---:|---:|'];
    for m in ('M2','K2','K3'):
        for ds in ('old','new'):
            pair=[next(r for r in cross if (r['dataset'],r['model'],r['seed'],r['family'],r['budget'])==(ds,m,'mean',f,'all')) for f in FAM];lines.append('|'+m+'|'+ds+'|'+'|'.join(fmt(q['correct_mm'])+' / '+fmt(q['adv_swapped_mm']) for q in pair)+'|')
    lines+=['','均为相同 20 个开发验证身份、每策略前三套命令、随机/分散、预算 1/3/5/10、相同供体规则、目标正确命中定义的未触碰掩码和根相对顶点计算。重新前向既有 M2/K2/K3 的三个种子，不以不同口径的归档表拼接。上表反映数据版本与已训练模型的交互，不能把差异唯一归因于某一种生成因素。','', '## 可学性与梯度诊断',''];
    for f in FAM:
        for metric in ('distal_deg','endpoint_mm','upstream_deg'):
            rr=[next(r for r in lear if (r['model'],r['family'],r['protocol'],r['budget'],r['metric'])==(m,f,'both','10',metric)) for m in ('train_mean','count','command','probe_only')];lines.append(f"- {f} {metric}：训练均值 / 计数 / 命令 / 原始探测 = "+' / '.join(fmt(r['correct']) for r in rr)+f"；探测互换优势 {fmt(rr[-1]['adv_swapped'])} [{fmt(rr[-1]['swapped_lo95'])}, {fmt(rr[-1]['swapped_hi95'])}]。")
        gd=next(r for r in diag if r['kind']=='frozen_K1' and r['family']==f);lines.append(f"- {f}：有效命中在目标侧肢链线段 80 mm 内的比例 {float(gd['fraction_hits_within80mm_intended_chain']):.1%}；K1 网格复现命中的比例 {float(gd['common_hit_recall']):.1%}，共同命中的量程 MAE {fmt(1000*float(gd['common_hit_MAE_m']))} mm；GT 根偏移仅诊断 {fmt(1000*float(gd['root_camera_offset_m_GT_diagnostic']))} mm。")
    for kind in ('K2','K3'):
        for f in FAM:
            rr=[next(r for r in conv if (r['kind'],r['family'],r['budget'],r['step'])==(kind,f,'10',str(step))) for step in (300,1000,3000,6000)];lines.append(f"- {kind} {f}，单种子连续训练 300/1000/3000/6000 步，十次探测的正确 PVE："+' / '.join(fmt(r['correct_mm']) for r in rr)+' mm；互换优势：'+' / '.join(fmt(r['adv_swapped_mm']) for r in rr)+' mm。')
        ds=[r for r in diag if r['kind']==kind and r['scope']=='periodic_train_batches'];new=ds[-1];lines.append(f"- {kind} 后一阶段抽样训练批次，命中项在 350 mm 截断的比例 {float(new['clip350_fraction']):.1%}，编码器/注意力总损失梯度范数 {float(new['probe_encoder_grad']):.5f}/{float(new['attention_grad']):.5f}。命中与自由空间对两个输出头的加权梯度、预测/GT 方差及交换输出变化分别见诊断和收敛表。")
    lines+=['','## 如何解释','', '膝部原始探测在端点预测上相比训练均值及互换观测提供连续信息；若膝仍未达标，优先处理解码器与残差监督。肘的上游旋转及端点信息明显更弱，优先改进测点可观测性、动作采样策略；不再根据绝对 PVE 单独推荐模型。无部署可用的独立全局对齐，本轮保持原光学坐标和全局平移。R2/R3 的预测交点、量程及命中差异是未对齐的研究特征；不能将其解释为真值几何约束。R1 不依赖这类交点，单独给出。','', '## 口径与限制','', '探测单模态仅输入 10 维测距事件与已知姿态族；尺度用训练集按族估计。预测两角、两根相对端点和两父链 6D 旋转表示，评分分别为角度 MAE、端点欧氏误差及正交化后的测地角。每个非均值模型 2,200 次更新；不输入身份、对号或候选角。', '', 'R1–R4 每个种子 1,600 次 AdamW，6 对/12 状态，每对共享命令和前缀；残差端零初始化、八角有界，完全冻结 K1 和 SAM。R1 原始射线及有效/命中/距离，R2/R3 加固定 K1 网格的预测命中、预测量程、差值及不一致位，R4 保留命令及有效状态但移除测距、命中与几何特征；不给残差直接 RGB 通道。绝对隐藏、端点、可见保持、父旋转、屈曲角和先验偏离权重 1/.5/.35/.2/.25/.008；仅 R3 加权 1 的可区分配对根相对位移。R5 以 K1 起步仅优化八角，命中终点至 1024 个预测网格采样点的 30 mm Huber，25 mm 管径代理自由空间与角先验权重 .5/.04，10 次目标评估含初始候选。无 GT 对应、GT 对齐与位移头。', '', '主要评分不筛未命中；区分子集需两状态共同有效且命中位不同或共同命中量程差 >6 mm。均先平均种子，再以身份进行 4,000 次配对 bootstrap；种子不替代身份。误差单位 mm，父旋转与角度误差单位度，观测条件姿态变化采用正确/互换八角欧氏距离（rad）。可见降级相对 K1 的均值容忍度 1 mm，各种子收益须正；10 次时同时要求 PVE 降幅 ≥10%、互换优势 ≥10 mm、两者配对下界 >0，四档预算优势不下降超过 0.5 mm。', '', '定例图：固定首个开发验证身份、两族各 A1/A2 第一对的第一状态；随机第一套，十次，试点种子。展示 GT / K1 / 正确 / 互换，统一尺度，仅逐身减根，不做 GT 旋转对齐。未评估独立身份、官方测试或实体探测；未公开资产、权重或缓存。'];(OUT/'report_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
