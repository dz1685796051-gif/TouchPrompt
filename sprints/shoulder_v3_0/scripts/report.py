import csv,json,sys,collections,statistics,os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
OUT=Path(os.environ['TOUCHPROMPT_OUTPUT_ROOT']).expanduser().resolve();MET=['untouched_mm','center_mm','span_mm','roi_pve_mm','far_pve_mm','after_global_translation_alignment_mm','hit','usable','reg_ok'];DEV={f'M{i:03}' for i in range(130,150)}

def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def report(mode,step,seed=7201):
    d=OUT/mode;r=d/f'report_{seed}_{step}';r.mkdir(exist_ok=True);groups=collections.defaultdict(lambda:np.zeros(len(MET)+1));frames=sorted(p.parent for p in d.glob('M*/p*/o*/*/geometry.csv') if p.parts[-5] in DEV);assert frames;cases=[]; unique=[];seenframes=0;expected=60 if mode=='pilot' else 2000
    for p in frames:
        ident,pose,occ,mot=p.parts[-4:];learned=p/f'learned_{seed}_{step}.csv'; files=[p/'geometry.csv']
        if learned.exists():files.append(learned);seenframes+=1
        if mot=='static':
            with (p/'attempts.csv').open() as f:unique.extend(csv.DictReader(f))
        for path in files:
            with path.open() as f:
                for z in csv.DictReader(f):
                    vals=np.array([float(z[k]) for k in MET]+[1.]);assert np.isfinite(vals).all();m=z['method'];conditions=['all','noise'+z['noise_mm'],mot,occ,f'{mot}_{occ}_noise'+z['noise_mm'],('right','left')[int(z['side'])],('A_to_B','B_to_A')[int(z['input_member'])]]
                    for th in ['20','30','50']:
                        if z['contam'+th]=='0':conditions.append('exclude'+th)
                    for cond in conditions:groups[cond,m,ident]+=vals
                    if m=='RGBD' and mot=='static' and z['noise_mm']=='0':cases.append((float(z['untouched_mm']),p,int(z['hit']),int(z['input_member']),int(z['side'])))
    records=[]; boot=[]; ag={key:value[:-1]/value[-1] for key,value in groups.items()}; keys=sorted(set((c,m) for c,m,i in ag));byid=[]
    for (c,m,i),x in ag.items():byid.append(dict(condition=c,method=m,identity=i,n=int(groups[c,m,i][-1]),**dict(zip(MET,x))))
    for cond,m in keys:
        ids=sorted(i for c,me,i in ag if (c,me)==(cond,m)); av=np.stack([ag[cond,m,i] for i in ids]); records.append(dict(condition=cond,method=m,identities=len(ids),rows=int(sum(groups[cond,m,i][-1] for i in ids)),**dict(zip(MET,av.mean(0)))))
        for ref in ('RGBD','translation_estimated','external','no_uv','no_history','prior_only'):
            if m==ref or not all((cond,ref,i) in ag for i in ids):continue
            if not all(groups[cond,m,i][-1]==groups[cond,ref,i][-1] for i in ids):continue
            delta=av[:,0]-np.array([ag[cond,ref,i][0] for i in ids]);rng=np.random.default_rng(7201);b=delta[rng.integers(len(ids),size=(4000,len(ids)))].mean(1);l,h=np.percentile(b,[2.5,97.5]);boot.append(dict(condition=cond,method=m,reference=ref,identities=len(ids),diff_mm=delta.mean(),lo95=l,hi95=h,bootstrap=4000))
    write(r/'by_identity.csv',byid);write(r/'conditions.csv',records);write(r/'paired_bootstrap.csv',boot); main=[a for a in records if a['condition']=='all'];main.sort(key=lambda a:a['untouched_mm']);write(r/'main.csv',main);cases.sort(key=lambda x:x[0]);selection=[('fixed',next(z for z in cases if z[1]==frames[0].parent/'static') if any(z[1]==frames[0].parent/'static' for z in cases) else cases[0]),('median',cases[len(cases)//2])];fails=[x for x in cases if not x[2]];selection.append(('miss' if fails else 'worst',(fails or cases)[-1]));panel=Image.new('RGB',(960,225),'white');dr=ImageDraw.Draw(panel)
    for j,(label,(err,p,hit,input_,side)) in enumerate(selection):
        img=Image.open(p/'rgb.png').resize((320,180));panel.paste(img,(j*320,0));dr.text((j*320+5,183),f'{label}: {p.parts[-4]} {p.parts[-3]} {p.parts[-2]} | hit={hit}\nside={side} A/B={input_}  RGBD untouched {err:.1f} mm',fill='black')
    panel.save(r/'cases.png');curves=Image.new('RGB',(1050,410),'white');g=ImageDraw.Draw(curves);cols=['#2f63a0','#bd4537','#3b985a','#775599'];methods=['RGBD','translation_stale','translation_estimated','RBF_estimated']; allcond={ (z['method'],z['condition']):z['untouched_mm'] for z in records};g.text((15,8),'Untouched target error (mm), equal weight per identity',fill='black')
    for m,col in zip(methods,cols):
        for panel_i,axis in enumerate([['static','rigid5','rigid15','rigid30','shrug'],['noise0','noise5']]):
            pts=[]
            for k,name in enumerate(axis):
                x=50+panel_i*550+k*(100 if panel_i==0 else 210); y=315-3*allcond[m,name];pts.append((x,y));g.text((x-13,325),name,fill='black');g.ellipse((x-2,y-2,x+2,y+2),fill=col)
            g.line(pts,fill=col,width=2)
        g.text((20+methods.index(m)*240,373),m,fill=col)
    for h in range(0,101,20):g.text((4,309-3*h),str(h),fill='gray')
    curves.save(r/'noise_motion.png'); cnt=len(unique); hits=sum(a['hit']=='True' for a in unique); cont=sum(a['contam30']=='True' for a in unique); status=dict(mode=mode,geometry_dev_frames=len(frames),learned_dev_frames=seenframes,expected_dev_frames=expected,seed=seed,step=step,independent_static_commands=cnt,hit=hits,contam30=cont,learned_evaluation_complete=seenframes==expected,strict_counterfactual='未构造通过同图同命令同历史审核的严格对子');(r/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n');rows='\n'.join(f"|{x['method']}|{x['untouched_mm']:.2f}|{x['center_mm']:.2f}|{x['span_mm']:.2f}|{x['roi_pve_mm']:.2f}|" for x in main)
    (r/'报告_zh.md').write_text(f'''# V3.0 肩部仿真：{mode}，种子 {seed}，{step} 步

已运行开发验证的几何帧 {len(frames)}/{expected}，学习对照帧 {seenframes}/{expected}。四点核验见外部结果根目录 `topology/audit.json` 与四视图。试点只验证工程链，不作泛化或物理部署结论。`untouched` 是同一肩未输入端在基座系的欧氏误差；按身份先平均。全尝试表不筛命中；以下单位 mm。学习行仅在其已评分帧上解释；未齐时不做跨方法优劣结论。

|方法|未触端|中点|跨度|固定肩区 PVE|
|---|---:|---:|---:|---:|
{rows}

开发静态独立射线 {cnt} 条、命中 {hits} 条、误入未触端 30 mm 邻域 {cont} 条。按不同噪声/运动重复评分不增加独立射线数。每帧 `attempts.csv` 保留失败；`registration.json` 给估计内点、残差或失败原因。`conditions.csv` 分列阈值排除、噪声、运动、遮挡和方向，`paired_bootstrap.csv` 为身份配对差值与 4000 次重采样区间（负差为改善）。`after_global_translation_alignment_mm` 仅去共同平移，不是刚体旋转对齐。红利若只在中点，不能称为局部形状重建。辅助预算 2/3/5 见静态帧 `auxiliary.csv`；固定其他肩区的污染行不能当作未触区域得分。

**已运行与代理：**真正的 MHR 形姿和 SAM 推理、注册深度尺度公式和生产前景筛选；相机使用静态实测标定，图像为仿真渲染，检测框和遮挡为外观代理。`translation/RBF_oracle` 使用真值运动，仅上限；`estimated` 只用截至当前时刻的 RGB-D 特征。腕推进使用基座 Y 相向规则，非整机碰撞动力学。无真人、无 ROS 控制、无发布。严格反事实未构造，不把打乱当成功。只报告用于回退、监督及评估的已知字段，不公开权重或身份映射。
''');print(status,flush=True);return main
if __name__=='__main__':report(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 7201)
