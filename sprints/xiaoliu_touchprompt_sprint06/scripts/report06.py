"""Sprint06 report: five independent decisions, identity distribution, rejections and failures."""
from base06 import *
import html,json,base64,argparse

E=html.escape
def tbl(cols,data):
    cell=lambda x,t:'<tr>'+''.join('<'+t+'>'+E(str(v))+'</'+t+'>' for v in x)+'</tr>'
    return '<div class="scroll"><table><thead>'+cell(cols,'th')+'</thead><tbody>'+''.join(cell(x,'td') for x in data)+'</tbody></table></div>'
def fmt(v,d=2):
    try:return f'{float(v):.{d}f}'
    except (TypeError,ValueError):return str(v) if v not in (None,'') else ''

def facts():
    rd=lambda f:read(O/f)
    return dict(sm=rd('figure_assets/method_summary06.csv'),eff=rd('figure_assets/paired_effects06.csv'),
                gate=rd('figure_assets/gate_evaluation.csv'),null=rd('figure_assets/null_reliability.csv'),
                dec=rd('pose_translation_decomposition.csv'),ws=rd('robot_workspace_feasibility.csv'),
                aud=rd('figure_assets/workspace_audit.csv'),run=rd('figure_assets/runtime_summary.csv'),
                boot=rd('paired_model_vs_map.csv'),manifest=rd('figure_assets/figure_manifest.csv'),
                proto=json.loads((O/'frozen_protocol.json').read_text()))
def sm(F,m,reg,key='mean_mm'):return float(next(r[key] for r in F['sm'] if r['method']==m and r['region']==reg))
def gt(F,m,key):return next((r for r in F['gate'] if r['method']==m and r.get(key) not in ('',None)),{})
def ef(F,label,reg):return next((r for r in F['eff'] if r['contrast']==label and r['region']==reg),{})

def decisions(F):
    a3=gt(F,'A3','gate1_uncontacted_task_gain_pct');l3=gt(F,'L3','gate1_uncontacted_task_gain_pct')
    ff=lambda r,k:float(r[k]) if r.get(k) not in ('',None) else 0.
    g3=ff(a3,'gate3_full_degradation_mm');gv=ff(a3,'gate3_visible_degradation_mm')
    g2=ff(gt(F,'A3','gate2_correct_vs_swapped_mean_mm'),'gate2_ci_low_mm')
    boot=next(r for r in F['boot'] if r['region']=='uncontacted' and r['method']=='P2-Hybrid-Metric vs KinematicMAP')
    n=next(r for r in F['gate'] if r['method']=='gate5')
    nullbad=int(n.get('gate5_null_methods_with_changes',0))
    a6=sm(F,'A6','uncontacted');a6l3=ef(F,'L3 vs A6 equal budget','uncontacted')
    gain=float(a3.get('gate1_uncontacted_task_gain_pct',0))
    innovation=nullbad==0 and g3<=2 and gv<=2 and g2>0
    out=[]
    out.append(('Learning-based Prompt Contribution','NO-GO' if not innovation else 'GO',
      f'A3 未接触任务区相对 G1 改善 {gain:.1f}% (门槛 10%)；相对 A5/KinematicMAP 的直接配对 bootstrap 为 {float(boot["mean_mm"]):.2f} mm, CI [{float(boot["ci_low_mm"]):.2f},{float(boot["ci_high_mm"]):.2f}]；'
      f'A3 全身/可见区退化 {g3:.2f}/{gv:.2f} mm (门槛各 <=2 mm)；正确-交换配对收益下界 {g2:.2f} mm；空/无效/低可靠条件下仍有 {nullbad} 个方法-条件组合产生无依据参数变化。'
      f'门槛 4：A3 相对等预算增强 MAP A6 ({a6:.2f} mm) 的配对差异 {float(ef(F,"A3 vs equal-budget enhanced MAP","uncontacted").get("mean_b_minus_a_mm",0)):.2f} mm '
      f'CI [{float(ef(F,"A3 vs equal-budget enhanced MAP","uncontacted").get("ci_low_mm",0)):.2f},{float(ef(F,"A3 vs equal-budget enhanced MAP","uncontacted").get("ci_high_mm",0)):.2f}]，'
      f'即局部区域有明确优势，但 L3 相对 A6 的配对差异 {float(a6l3.get("mean_b_minus_a_mm",0)):.2f} mm '
      f'CI [{float(a6l3.get("ci_low_mm",0)):.2f},{float(a6l3.get("ci_high_mm",0)):.2f}] 跨 0，且视觉一致性门槛未通过。'
      '学习式 Prompt 未在保持视觉几何的同时形成可声明的创新优势；按冻结门槛停止扩展网络。'))
    out.append(('Visual Consistency','NO-GO' if max(g3,gv)>2 else 'GO',
      f'A3 全身平均 {sm(F,"A3","all"):.2f} mm vs G1 {sm(F,"A0","all"):.2f} mm；可见区 {sm(F,"A3","visible"):.2f} mm vs G1 {sm(F,"A0","visible"):.2f} mm。'
      '可见 RGB-D 筛选只用于候选接受/拒绝，不用于读取 GT 误差调参。A6/L3 的筛选前可见深度 MAE 与拒绝率见 figure_assets/null_reliability.csv 与 figure_assets/method_summary06.csv。'))
    out.append(('Physical Measurement Compatibility','HOLD',
      '十维事件语义与区间误差保持；十五维理想射线皮肤点仅是模拟点观测，有限探头中心行程不是皮肤点。'
      '部署形态桥只能生成带区间约束的派生几何假设，且必须与等信息的几何区间法比较。真机 taxel、腕力、编码器时基、贴片到 FK 与手眼标定全部待确认，无合成噪声替代。'))
    legal=sum(int(r['legal_position_direction']) for r in F['ws']);prot=sum(int(r['transit_protection']) for r in F['ws'])
    out.append(('Robot Feasibility','NO-GO',
      f'S06_workspace_screen_01 的 {len(F["ws"])} 个候选命令中，合法位置-方向组合 {legal}，端点+行程联合可行 {sum(1 for r in F["ws"] if r["endpoint_joint_feasible"]=="1" and r["stroke_joint_feasible"]=="1")}，保守过渡保护 {prot}。'
      '38 个查看器关节是枚举而非 38 个可规划自由度；S02/S05 离线模拟器只采样 7 个右臂关节，其余锁 home。未启动完整探测矩阵与锁定 GT Oracle。'))
    out.append(('RA-L Readiness','NO-GO',
      '五项开发门槛未整体通过；无正式独立测试身份、无真机传感器准备完成、无联合实验、无投稿审批。'
      '下一步优先传感器表示与观测分布、机器人可达布置，而不是扩大网络或重跑完整矩阵。'))
    return out

def decision_md(F,D):
    lines=['# TouchPrompt RA-L Sprint 06｜局部物理 Prompt 与视觉一致性','','父提交：`beafb8f3`。冻结门槛先于结果写入 `frozen_protocol.json`；全部为离线合成开发分析，无新训练、无 SI000–SI049、无正式独立测试身份。','','## 五项独立判断','']
    for k,v,t in D:lines.append(f'- **{k}：{v}。** {t}')
    lines+=['','## 冻结门槛与结果','','| 门槛 | 要求 | 实测 |','|---|---|---|']
    for m in ['A3','L3','L4','A6','L0']:
        r=gt(F,m,'gate1_uncontacted_task_gain_pct')
        if r:lines.append(f'| {m} 未接触任务区改善 | >=10% | {fmt(r.get("gate1_uncontacted_task_gain_pct"),1)}% / 通过={r.get("gate1_pass")} |')
    for m in ['A3','L3','L4']:
        r=gt(F,m,'gate2_correct_vs_swapped_mean_mm')
        if r:lines.append(f'| {m} 正确-交换配对下界 | >0 mm | {fmt(r.get("gate2_ci_low_mm"))} mm |')
    r4=next((r for r in F['gate'] if r['method']=='gate4'),{});r5=next((r for r in F['gate'] if r['method']=='gate5'),{})
    lines.append(f'| A3 相对等预算 A6 的局部优势 | 明确且视觉门槛同时成立 | {fmt(r4.get("gate4_A3_vs_A6_uncontacted_mm"))} mm, CI [{fmt(r4.get("gate4_A3_vs_A6_ci_low_mm"))},{fmt(r4.get("gate4_A3_vs_A6_ci_high_mm"))}]; L3 相对 A6 CI [{fmt(r4.get("gate4_L3_vs_A6_ci_low_mm"))},{fmt(r4.get("gate4_L3_vs_A6_ci_high_mm"))}] |')
    lines.append(f'| 空/无效/低可靠不产生无依据参数变化 | 0 个方法-条件组合 | {r5.get("gate5_null_methods_with_changes","")} |')
    lines+=['','完整逐身份分布、最差值、拒绝率、失败与 guard 见 `figure_assets/`、`local_prompt_results.csv`、`robot_workspace_feasibility.csv` 与 `local_evidence/`。','',
            '不上传私有整机模型、人体网格、权重、原始视觉数据与内部标定信息；本地证据包单独交付。']
    return '\n'.join(lines)+'\n'

def make(dest,local,F,D):
    P=[];H=lambda t:P.append('<h2>'+E(t)+'</h2>');T=lambda t:P.append('<p>'+E(t)+'</p>');DD=lambda x:P.append(x)
    DD('<small>离线合成开发 · beafb8f3 · 冻结权重 · 无新训练 · 无正式测试身份 · 无真机接触数据</small><h1>TouchPrompt Sprint 06：学习式物理 Prompt 能否在保持视觉几何的同时超过传统优化？</h1>')
    DD('<p class="lead">结论：不能。学习式 Prompt 在未接触任务区有局部收益，但伴随全身与可见区退化、空/低可靠条件下的无依据参数变化，且未超过等预算增强 MAP；机器人可达性筛查也未通过。</p>')
    H('五项独立判断');DD(tbl(['项目','判断','依据与边界'],D))
    H('冻结门槛（读结果前写定）');DD(tbl(['编号','门槛'],list(F['proto']['gates'].items())))
    H('方法定义');DD(tbl(['编号','定义'],[('A0-A6',F['proto']['contribution']),('L0-L4',F['proto']['local_prompt']),('事件',F['proto']['events']),('机器人',F['proto']['robot']),('传感器',F['proto']['sensor'])]))
    H('逐身份分布、最差值与拒绝率')
    DD(tbl(['方法','区域','均值 mm','中位 mm','最差 mm','拒绝率','平均耗时 ms'],
      [[r['method'],r['region'],fmt(r['mean_mm']),fmt(r['median_mm']),fmt(r['worst_mm']),fmt(r['rejection_rate'],3),fmt(r['mean_compute_ms'],1)] for r in F['sm']]))
    H('配对 bootstrap（seed 606, 2000 draws）')
    DD(tbl(['对照','区域','B-A 均值 mm','CI 下界','CI 上界','中位 mm'],
      [[r['contrast'],r['region'],fmt(r['mean_b_minus_a_mm']),fmt(r['ci_low_mm']),fmt(r['ci_high_mm']),fmt(r['median_mm'])] for r in F['eff']]))
    H('门槛量化');DD(tbl(['方法','字段','数值'],[(r['method'],k,fmt(v,3)) for r in F['gate'] for k,v in r.items() if k!='method' and v not in ('',None)]))
    H('空/无效/低可靠条件');DD(tbl(['方法','条件','行数','参数变化','变化率','平均平移增量 mm','平均姿态增量','回退 G1'],
      [[r['method'],r['condition'],r['rows'],r['parameter_changes'],fmt(r['change_rate'],3),fmt(r['mean_translation_increment_mm']),fmt(r['mean_pose_delta_norm'],3),r['rejected_to_G1']] for r in F['null']]))
    H('位姿与相机平移分解（M130 s0 correct-10）')
    DD(tbl(['方法','相机增量 xyz mm','相机模长 mm','姿态维度','姿态增量模长','形状增量','根旋转代理 deg','未接触 mm','全身 mm','可见 mm','状态'],
      [[r['method'],f'{fmt(r["camera_dx_mm"])},{fmt(r["camera_dy_mm"])},{fmt(r["camera_dz_mm"])}',fmt(r['camera_increment_norm_mm']),r.get('mhr_pose_dim',''),fmt(r.get('pose_increment_norm')),fmt(r.get('shape_increment_norm')),fmt(r.get('root_orientation_proxy_deg')),fmt(r.get('uncontacted_mm')),fmt(r.get('all_mm')),fmt(r.get('visible_mm')),r.get('status','')] for r in F['dec']]))
    T('实际缓存的 MHR 位姿向量为 204 维，冻结协议中「519 维」是描述性笔误；本轮按原生 204 维归档，未改动任何指标或门槛。')
    H('机器人可达性');DD(tbl(['命令','任务区','最近自由 FK 端点 mm','位置-方向合法','端点可行','行程可行','过渡保护','guard 原因'],
      [[r['command'],r['in_task_region'],fmt(r['nearest_free_FK_endpoint_mm'],1),r['legal_position_direction'],r['endpoint_joint_feasible'],r['stroke_joint_feasible'],r['transit_protection'],r['guard_reason']] for r in F['ws']]))
    H('绘图资产')
    for r in F['manifest']:
        p=O/'figure_assets'/r['file'];src='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode() if local else 'figure_assets/'+r['file']
        DD('<figure><img src="'+src+'" alt="'+E(r['file'])+'"><figcaption>'+E(r['file'])+' · SHA256 '+E(r['sha256'][:16])+'</figcaption></figure>')
    H('实际代码（冻结实现）')
    for name,fn in [('map_fit (等预算 A6/L3)',(O/'scripts/prompt06.py')),('workspace06.freeze (布置冻结)',(O/'scripts/workspace06.py'))]:
        src=fn.read_text().splitlines();start=next(i for i,l in enumerate(src) if l.startswith(('def map_fit','def freeze')) and (name.startswith('map_fit')==l.startswith('def map_fit')))
        body='\n'.join(src[start:start+14]);DD('<h3>'+E(name)+'</h3><pre>'+E(body)+'</pre>')
    H('运行与授权')
    DD(tbl(['项目','数值'],list(F['run'][0].items())))
    T('本地完整证据：`local_evidence/parameter_increments.npz` 与 `S06_workspace_screen_01.npz`。公开版不含私有整机 XML/URDF/STL、人体网格、权重、原始视觉数据与内部标定信息。作者、CRediT、资助、利益冲突与 AI 使用声明尚未由责任作者核定。')
    css='body{font:15px/1.65 system-ui,sans-serif;max-width:1100px;margin:36px auto;padding:0 22px;color:#1b2430}h1{font-size:27px}h2{margin-top:34px;border-bottom:1px solid #dde3ea;padding-bottom:6px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #dde3ea;padding:5px 8px;text-align:left}th{background:#f3f6fa}.scroll{overflow-x:auto}figure{margin:18px 0}img{max-width:100%;border:1px solid #dde3ea}figcaption,small{color:#5a6675}pre{background:#f3f6fa;padding:12px;overflow-x:auto;font-size:12px}.lead{font-size:17px;background:#f3f6fa;padding:14px;border-left:4px solid #4c72b0}'
    (dest/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>TouchPrompt Sprint 06</title><style>'+css+'</style>'+''.join(P)+'</html>')
    (dest/'decision.md').write_text(decision_md(F,D))
    (dest/'decision_data.json').write_text(json.dumps(dict(parent='beafb8f3',decisions=[dict(item=k,decision=v,note=t) for k,v,t in D]),ensure_ascii=False,indent=2))

def main():
    a=argparse.ArgumentParser();a.add_argument('dest');a.add_argument('--local',action='store_true');x=a.parse_args();d=Path(x.dest);d.mkdir(parents=True,exist_ok=True)
    F=facts();D=decisions(F);make(d,x.local,F,D)
if __name__=='__main__':main()
