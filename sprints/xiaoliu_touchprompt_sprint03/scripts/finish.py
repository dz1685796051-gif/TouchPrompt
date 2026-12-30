import argparse,csv,html,json
from collections import Counter
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[1];EV=OUT/'local_evidence';FIG=OUT/'figure_assets'

def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def table(cols,rows):
    tr=lambda xs,t:'<tr>'+''.join('<'+t+'>'+html.escape(str(x))+'</'+t+'>' for x in xs)+'</tr>'
    return '<table><thead>'+tr(cols,'th')+'</thead><tbody>'+''.join(tr(x,'td') for x in rows)+'</tbody></table>'

def render(archive):
    rs=read(OUT/'failure_attribution.csv');p=[r for r in rs if r['policy']=='P2'];cross=read(FIG/'p2_archived_stops.csv');h=read(OUT/'hypothesis_coverage.csv');g=read(EV/'human_range.csv');fixtures=[r for r in read(OUT/'collision_validation.csv') if r['scope']=='analytic_fixture'];guards=Counter((r['policy'],r['guard_verdict']) for r in rs if 'guard' in r['status']);write(FIG/'guard_counts.csv',[dict(policy=k[0],verdict=k[1],attempts=v) for k,v in sorted(guards.items())]);geom=Counter((r['ideal_prior_ray_hit'],r['ideal_gt_ray_hit']) for r in p)
    widths=np.array([float(r['max_probe_motion_bracket_m'])*1000 for r in g]);deltas=np.abs([float(r['range_delta_m'])*1000 for r in g]);npass=sum(r['bracket']=='bounded' for r in g);ncase=sum(r['passed']=='1' for r in fixtures);assert ncase==len(fixtures) and npass==0
    write(OUT/'collision_validation.csv',fixtures+[dict(case=f"{r['identity']}_s{r['state']}_{r['policy']}_{r['attempt']}",scope='archived_human_hit_bracket',kind=r['bracket'],tolerance_m=.001,passed=int(r['bracket']=='bounded'),max_probe_motion_bracket_m=r['max_probe_motion_bracket_m'],projected_surface_difference_vs_archive_m=r['range_delta_m']) for r in g]);max_static=1000*max(float(r['error_m']) for r in fixtures if r['kind']=='static');max_sweep=1000*max(float(r['error_m']) for r in fixtures if r['kind']=='bracket')
    ids=['M130','M131','M132','M133'];coverage=[]
    for i in ids:
        a,b=sorted([r for r in h if r['identity']==i and r['K']=='64'],key=lambda r:r['state']);coverage.append([i,int(a['retained']),round(float(a['best_bilateral_max_endpoint_mm']),1),round(float(b['best_bilateral_max_endpoint_mm']),1),'通过' if a['joint_coverage_pass']==b['joint_coverage_pass']=='1' else '未过'])
    assert sum(x[-1]=='通过' for x in coverage)==1
    def pair_summary(pol):
        subset=[r for r in rs if r['policy']==pol];a={(r['identity'],r['attempt'],r['state']):r for r in subset};out=[]
        for ident in ids:
            total=ideal=0
            for n in range(1,11):
                x,y=[a[ident,str(n),s] for s in ('0','1')];joint=x['valid']==y['valid']=='1';h0,h1=[r['ideal_gt_ray_hit']=='1' for r in (x,y)];delta=abs(float(x['ideal_gt_range_m'])-float(y['ideal_gt_range_m'])) if h0 and h1 else 0.;dis=h0!=h1 or h0 and h1 and delta>.006
                total+=joint;ideal+=bool(dis)
            out.append(dict(identity=ident,policy=pol,pairs=10,jointly_valid=total,ideal_ray_discordant_pairs=ideal))
        return out
    pairs=pair_summary('P2');write(FIG/'ideal_vs_joint_valid.csv',pairs);joint=sum(r['jointly_valid'] for r in pairs);ideald=sum(r['ideal_ray_discordant_pairs'] for r in pairs)
    old=[r for r in read(archive/'probing_observability.csv') if r['policy']=='P2'];paired=[r for r in old if r['scope']=='paired_pose'];assert joint==sum(int(r['jointly_valid']) for r in paired);inform=sum(int(r['informative_pairs']) for r in paired);err=next(r for r in old if r['scope']=='LOIO_endpoint');write(OUT/'probing_observability.csv',[dict(sprint03_status='archived_S02_not_a_new_rollout',**r) for r in old]+[dict(policy=k,sprint03_status='not_run',reason='human range validation and hypothesis coverage did not pass',attempts='') for k in ['P5','P6','P7']]);write(OUT/'oracle_robot_results.csv',[dict(arm=k,level='robot_execution',status='not_run',attempts='',outcome='',reason='human pilot first-contact uncertainty gate did not pass; protections retained') for k in ['O0','O1','O2']]);(EV/'decisions.json').write_text(json.dumps({'Collision Validation':'NO-GO for contact-range-dependent execution; analytic fixtures pass','Robot Oracle':'NOT RUN','Hypothesis Coverage':'NO-GO','Deployable Reachability':'archived P2 NO-GO; P5-P7 NOT RUN','Observability':'archived P2 NO-GO; new policies NOT RUN','Model':'HOLD / NOT RUN'},indent=2))
    medaim=1000*np.median([float(r['prior_aim_to_gt_surface_m']) for r in p]);checks=[('Collision Validation','NO-GO（整体）',f'解析夹具 {ncase}/{len(fixtures)}；人体首次接触区间 {npass}/{len(g)} 达到 1 mm。静态间隙诊断有效，不解除路径保护。'),('Robot Oracle','未运行','O0、O1、O2 及三种路径比较均未启动。不是 0 命中，也不是判定机器人不可达。'),('Hypothesis Coverage','NO-GO','64 个候选时，仅 M130 的两姿态同时过门槛；要求至少 2/4 个身份。'),('Deployable Reachability','历史 P2 NO-GO；新策略未运行','P2 预定位 37/80，两姿态命中 1/40、0/40。未执行 P5–P7。'),('Observability','历史 P2 NO-GO；新策略未运行',f'P2 共同有效 {joint}/40，达到原分歧定义 {inform}/{joint}。理想射线分歧不能代替机器人观测。'),('Model','HOLD / 未运行','不重训，不重新评分冻结 K1long/K2long，不生成 model_results.csv。')]
    facts=[('首要偏差',f"P2 在 G1 先验上有 {geom['1','0']+geom['1','1']}/80 条理想中心射线命中，但在对应真实姿态上仅 {geom['1','1']+geom['0','1']}/80；{geom['1','0']} 条先验命中、真实表面漏触。计划瞄点到真实表面的距离中位数 {medaim:.1f} mm。这里只诊断既定方向和 145 mm 行程，不是说机器人换命令也不可能命中。"),('执行损耗','76 次终点有解后，23 次在预定位路径因自碰撞停止、16 次因其他连杆包围保护停止，剩 37 次到位。到位后：30 次完整漏触、4 次自碰撞、2 次保护停止、1 次有效接触。另 4 次端点 IK 未求得解。'),('5 条理想命中但未执行到接触','4 条停在预定位的肘部包围保护，1 条停在指尖离散采样保护。五条在触发时刻均有正间隙。P2 的全部 18 次 guard 则有 9 次确认碰撞、9 次仅在该位形确认保守误报；不能将后者改写成成功或重新开放路径。'),('量程口径',f'解析静态距离最大误差 {max_static:.3f} mm，解析首次接触区间中点最大误差 {max_sweep:.3f} mm。5 次有效命中均来自 M130，含一次跨策略重复轨迹。人体轨迹的首次接触探头运动上界区间宽 {widths.min():.2f}–{widths.max():.2f} mm；与历史投影表面量程的点估计差最大 {deltas.max():.2f} mm。后一个数不是独立真值误差，保守上界过宽也不证明实际误差超过 6 mm。'),('姿态信息',f'在 40 对相同 P2 命令中，理想中心射线有 {ideald} 对按旧定义出现分歧；真正执行的双方有效对中为 {inform}。历史留一身份端点误差：正确/交换 {float(err["probe_mm"]):.1f}/{float(err["swapped_mm"]):.1f} mm，仅命令（门控匹配）{float(err["command_valid_mm"]):.1f} mm，仅有效性 {float(err["valid_only_mm"]):.1f} mm，训练均值 {float(err["training_mean_mm"]):.1f} mm。没有样本特异性的姿态增益证据。'),('先验覆盖','每个身份的 64 个训练角提案均通过可见轮廓与可见深度筛选；这两项观察没有淘汰候选。隐藏表面平均误差可改善，但并不保证同一个候选将双侧端点都放进行程。表中最佳覆盖使用 GT 事后评分，部署时无权按该分数选姿态。')]
    md='# TouchPrompt Sprint 03｜开发域六项判断\n\n基线：5273e51d。仅离线合成场景。\n\n'+'\n'.join(f'- **{k}：{v}。** {t}' for k,v,t in checks)+'\n\n'+'\n\n'.join('**'+k+'。** '+v for k,v in facts)+'\n\n下一步应独立验证关节插值的更紧运动界与首次接触表面见证点，再改进部署可得的根/髋与下肢端点覆盖；不通过放宽守卫或继续复验模型来替代这两项工作。\n';(OUT/'decision.md').write_text(md)
    E=html.escape;sections=''.join('<h3>'+E(t)+'</h3><p>'+E(u)+'</p>' for t,u in facts);counts=table(['历史首停状态','理想射线命中','理想射线漏触','合计'],[(r['archived_first_stop'],r['ideal_ray_hit'],r['ideal_ray_miss'],r['attempts']) for r in cross]);coverage_table=table(['身份','K=64 保留','姿态0 双端点最优最大误差 / mm','姿态1 同口径 / mm','联合门槛'],coverage);files=['decision.md','frozen_protocol.json','failure_attribution.csv','collision_validation.csv','oracle_robot_results.csv','hypothesis_coverage.csv','probing_observability.csv','figure_assets/p2_archived_stops.csv','figure_assets/guard_counts.csv','figure_assets/ideal_vs_joint_valid.csv'];links=' · '.join('<a href="'+f+'">'+f+'</a>' for f in files)
    (OUT/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TouchPrompt Sprint 03｜失败归因</title><style>body{max-width:1050px;margin:3em auto;padding:0 1em;font:17px/1.65 system-ui;color:#172b3c}h1,h2{line-height:1.25}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #ccd6dc;padding:.5em;text-align:left}th{background:#eef4f7}a{color:#074c74;overflow-wrap:anywhere}img{max-width:100%}small{color:#415864}</style><main><small>离线合成开发域 · M130–M133 · parent 5273e51d</small><h1>为什么 76 个终点解只得到 1 次接触？</h1><p>目标偏差和执行中止同时存在。只改变路径，不能让原本偏离人体的中心射线对准目标；只撤掉保护，也不能把终点解变成安全接触。</p><h2>六项判断</h2>'+table(['项目','判定','依据 / 边界'],checks)+'<h2>分离两类失败</h2>'+sections+'<h2>P2 的全部 80 次尝试</h2>'+counts+'<h2>训练先验的覆盖能力</h2>'+coverage_table+'<p>同一模型参数拓扑下做开发域比较。证据不涉及真实手眼标定、真实人体接触或独立测试集。</p><img src="figure_assets/diagnosis.png" alt="左图按八种互斥首停原因区分理想射线是否会命中；右图比较四个身份两姿态的双端点误差与145毫米开发门槛。上表提供数字。"><h2>复核入口</h2><p>'+links+'</p><small>证据来源：Sprint 02 逐尝试与轨迹存档、冻结 RGB/G1 缓存和历史训练角；本轮解析夹具、位形查询、候选与覆盖评估。报告由脚本汇总，非论文投稿定稿，未经人工作者签核。</small></main></html>')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('sprint02',type=Path);render(a.parse_args().sprint02)
