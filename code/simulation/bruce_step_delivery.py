"""Audit, archive and honestly report the aligned step-world-model study."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'control')]
from export_native_crossing_hjepa import export,file_digest


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def paired(rows,other):
    seeds=sorted({r['seed'] for r in rows})
    wins=losses=ties=0;durations=[]
    for seed in seeds:
        h=next(r for r in rows if r['seed']==seed and r['method']=='hierarchy')
        b=next(r for r in rows if r['seed']==seed and r['method']==other)
        if h['success'] and not b['success']:wins+=1
        elif b['success'] and not h['success']:losses+=1
        else:ties+=1
        if h['success'] and b['success']:durations.append(h['duration_s']-b['duration_s'])
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return dict(wins=wins,losses=losses,ties=ties,independent_seed_clusters=len(seeds),
        exact_two_sided_p=p,positive_success_advantage_proven=wins>losses and p<.05,
        jointly_successful_duration_deltas_s=durations,
        duration_comparison_excludes_all_failures=True)


def audit(case):
    run=Path(case['run']);r=relocate_recorded_paths(json.loads((run/'result.json').read_text()));z=np.load(run/'trace.npz')
    phy=z['physics'];events=[json.loads(l) for l in (run/'step_decisions.jsonl').read_text().splitlines()]
    no_root=bool(np.max(abs(phy[:,3]))<1e-7)
    envelope=bool(np.all(abs(z['applied_motor_torque'])<=z['motor_envelope']+1e-5))
    observed=not r['feedback']['receives_base_truth'] and not r['feedback']['receives_contact_force']
    hold=bool(len(phy)>=150 and np.array_equal(phy[-150:,6],np.arange(1,151)))
    fullfeet=bool((phy[-1,7:9]>r['metrics']['required_foot_rear_x_m']).all())
    no_collision=not bool(phy[:,5].any());route=r['strategy']['type']
    bypass=bool(r.get('detour_route_audit',{}).get('horizontal_detour_verified',False))
    checks=dict(no_root_support=no_root,torque_within_envelope=envelope,observed_feedback_only=observed,
        full_soles_beyond_far_face=fullfeet,no_collision=no_collision,three_second_hold=hold,
        horizontal_route_verified=bypass if route=='bypass' else None)
    if not no_root or not envelope or not observed:raise ValueError(f'Invalid physical/sensor source: {run}')
    if r['success'] and not (fullfeet and no_collision and hold and (route!='bypass' or bypass)):
        raise ValueError(f'Invalid success label: {run}')
    if any(e['last_observation_s']>e['clock']+1e-8 for e in events):raise ValueError('Future observation used')
    decisions=[e for e in events if e['method'] in ('hierarchy','flat')]
    remaining=[e for e in events if e.get('decision_type')=='remaining_swing_capture']
    return dict(case,success=r['success'],outcome=r['outcome'],checks=checks,route=route,
        duration_s=r['time_s'],cycles=len(r['strategy'].get('events',events)),replanning_decisions=len(events),
        learned_replanning_decisions=len(decisions),remaining_phase_decisions=len(remaining),
        selected_indices=[e['selected'] for e in events],
        maximum_observation_lag_s=max((e['observation_lag_s'] for e in events),default=0.),
        torque_squared_time_Nm2_s=float(np.sum(z['applied_motor_torque']**2)*.001),
        max_tilt_deg=r['max_tilt_deg'],max_speed_rad_s=r['metrics']['max_motor_speed_rad_s'])


def archive(cases,out,name):
    import h5py
    if not cases:return None
    path=out/f'{name}.h5'
    if path.exists():raise FileExistsError('Use fresh report/archive output')
    export([Path(c['run']) for c in cases],path,allowed_strategies=('cross','bypass'))
    mapping={str(Path(c['run']).resolve()):c['split'] for c in cases}
    with h5py.File(path,'r+') as f:
        metadata=json.loads(f.attrs['metadata'])
        metadata.update(partition_by_source=mapping,canonical_action='Logged motor requests,not true measured torque',
            step_dataset='Additional causal40D observations and known24D task actions retained in raw run folders',
            evaluation_only=name.startswith('test'),root_support=False,PPO=False,hardware=False)
        f.attrs['metadata']=json.dumps(metadata,ensure_ascii=False)
    card=relocate_recorded_paths(json.loads(path.with_suffix('.json').read_text()));card.update(metadata);card['sha256']=file_digest(path)
    write(path.with_suffix('.json'),card)
    return dict(path=str(path),episodes=card['episodes'],successes=card['success_episodes'],failures=card['failure_episodes'],sha256=card['sha256'])


def render(rows,out):
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=['rule','flat','hierarchy'];counts=[sum(r['success'] for r in rows if r['method']==m) for m in methods]
    totals=[sum(r['method']==m for r in rows) for m in methods]
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    bars=ax.bar(['Strong rule','Flat JEPA','Hierarchical JEPA'],[s/n for s,n in zip(counts,totals)],color=['#657b83','#d5963e','#4779aa'])
    for bar,s,n in zip(bars,counts,totals):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,f'{s}/{n}',ha='center')
    ax.set(ylim=(0,1.16),ylabel='Qualified physical success rate',title='Frozen new-noise / held-out-from-fit shape evaluation')
    fig.savefig(out/'paired_success_rates.png',dpi=180);plt.close(fig)
    successes=[r for r in rows if r['success'] and r['method']=='hierarchy']
    if not successes:return None
    selected=successes[0];cap=cv2.VideoCapture(str(Path(selected['run'])/'execution.mp4'))
    writer=cv2.VideoWriter(str(out/'learned_replanning_3x.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(224,280))
    index=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if index%3==0:
                canvas=np.full((280,224,3),245,dtype='uint8');canvas[:224]=cv2.resize(frame,(224,224))
                for y,text in [(240,f'3x; sim t={index/50:.2f}s'),(257,f"H-JEPA; seed{selected['seed']}"),(274,f"{selected['replanning_decisions']} observed-state decisions")]:
                    cv2.putText(canvas,text,(4,y),cv2.FONT_HERSHEY_SIMPLEX,.39,(25,25,25),1)
                writer.write(canvas)
            index+=1
    finally:cap.release();writer.release()
    # Diagnostic world-space sole paths are plotted only after execution.
    z=np.load(Path(selected['run'])/'trace.npz');center=z['foot_bounds'].mean(2)
    fig,ax=plt.subplots(figsize=(5,6),constrained_layout=True)
    from matplotlib.patches import Rectangle
    width=selected['width'];ax.add_patch(Rectangle((.08,-width/2),.05,width,color='gray',alpha=.5))
    for side,label in [(0,'Right sole'),(1,'Left sole')]:ax.plot(center[:,side,0],center[:,side,1],label=label)
    ax.set(xlabel='Forward X (m)',ylabel='Lateral Y (m)',title=f"Actual qualified {selected['route']}; seed{selected['seed']}")
    ax.axis('equal');ax.legend();fig.savefig(out/'successful_physical_route.png',dpi=180);plt.close(fig)
    return dict(source=selected['run'],selection='First qualified hierarchy success in frozen protocol order',
        preview=str(out/'learned_replanning_3x.mp4'),actual_video=str(Path(selected['run'])/'execution.mp4'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--collection',type=Path,nargs='+',required=True);p.add_argument('--export',action='store_true')
    a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to((ROOT).parent):raise ValueError('Workspace output required')
    out.mkdir(parents=True,exist_ok=False)
    study=relocate_recorded_paths(json.loads((a.study/'summary.json').read_text()));protocol=relocate_recorded_paths(json.loads((a.study/'protocol.json').read_text()))
    if study['software_errors'] or not study['source_integrity']:raise ValueError('Incomplete/software-failed study')
    changed=[path for path,h in protocol['frozen_sha256'].items() if file_digest(Path(path))!=h]
    if changed:raise ValueError(f'Frozen evaluation inputs changed: {changed}')
    equivalence=[];used_models=Path(protocol['models'])
    # A metadata-only training-script extension was added while v1 waited for
    # collection. V2 was launched fresh from final source. Reuse physics only
    # after every corresponding model tensor has been verified bit-identical.
    if a.models.resolve()!=used_models.resolve():
        for path in sorted(used_models.glob('*/last.pt')):
            other=a.models/path.parent.name/'last.pt'
            left=torch.load(path,map_location='cpu',weights_only=False)
            right=torch.load(other,map_location='cpu',weights_only=False)
            exact=left['state_dict'].keys()==right['state_dict'].keys() and all(torch.equal(v,right['state_dict'][k]) for k,v in left['state_dict'].items())
            if not exact:raise ValueError(f'Physics cannot be reused for different weights: {path}')
            equivalence.append(dict(arm=path.parent.name,all_model_tensors_bit_identical=True,
                evaluated_checkpoint=str(path),delivery_checkpoint=str(other),
                evaluated_sha256=file_digest(path),delivery_sha256=file_digest(other)))
        if len(equivalence)!=12:raise ValueError('Expected all12 matched arms')
    trained=relocate_recorded_paths(json.loads((a.models/'summary.json').read_text()))
    training_protocol=relocate_recorded_paths(json.loads((a.models/'protocol.json').read_text()))
    candidate_family=training_protocol.get('candidate_family','step_length_grid_v1')
    if not trained['all_arms_complete'] or not trained['frozen_input_integrity']:raise ValueError('Incomplete final training')
    if any(file_digest(Path(path))!=h for path,h in training_protocol['frozen_sha256'].items()):raise ValueError('Final training source changed')
    rows=[audit(c) for c in protocol['cases']]
    collected=[]
    for directory in a.collection:
        s=relocate_recorded_paths(json.loads((directory/'summary.json').read_text()));pr=relocate_recorded_paths(json.loads((directory/'protocol.json').read_text()))
        if s['software_errors'] or not s['source_integrity']:raise ValueError('Invalid collection')
        collected.extend(pr['cases'])
    models=trained['results'];groups={m:dict(successes=sum(r['success'] for r in rows if r['method']==m),
        trials=sum(r['method']==m for r in rows),
        qualified_event_replanning_successes=sum(r['success'] and r['remaining_phase_decisions']>0 for r in rows if r['method']==m),
        qualified_continuous_replanning_successes=sum(r['success'] and r['learned_replanning_decisions']>=2 for r in rows if r['method']==m)) for m in ('rule','flat','hierarchy')}
    comparisons={m:paired(rows,m) for m in ('rule','flat')}
    exports=[]
    if a.export:
        for split in ('train','val'):
            exports.append(archive([c for c in collected if c['split']==split],out,f'fit_{split}'))
        exports.append(archive(protocol['cases'],out,'test_frozen'))
    media=render(rows,out)
    report=dict(physical_results=rows,groups=groups,paired_comparisons=comparisons,
        all_physical_and_causality_checks_pass=True,model_results=models,checkpoint_equivalence=equivalence,
        new_fit_episodes=len(collected),new_test_executions=len(rows),
        new_successes=sum(relocate_recorded_paths(json.loads((Path(c['run'])/'result.json').read_text()))['success'] for c in collected)+sum(r['success'] for r in rows),
        new_failures=sum(not relocate_recorded_paths(json.loads((Path(c['run'])/'result.json').read_text()))['success'] for c in collected)+sum(not r['success'] for r in rows),
        training_windows_not_independent=True,readout_seeds_share_frozen_visual_parent_seed42=True,
        matched_capacity_scope='New trainable predictors and shared auxiliary only; frozen H/flat backbones are not identical total parameter budgets',
        real_data_scope='Previously archived local motor/IMU/contact auxiliary only;no new hardware or fabricated real visual/macro labels',
        fine_gate_scope='0.96sec is mostly prelift transfer; passing it alone does not qualify crossing or long-horizon recovery',
        action_coverage=relocate_recorded_paths(json.loads((a.models/'action_schema.json').read_text()))['train_target_coverage'],
        H_advantage_over_strong_rule_proven=comparisons['rule']['positive_success_advantage_proven'],
        candidate_family=candidate_family,
        reliable_general_unseen_obstacle_control_proven=False,
        whole_project_complete=False,PPO=False,hardware=False,exports=exports,media=media)
    write(out/'report.json',report)
    lines=['BRUCE H-JEPA：逐步世界模型与冻结仿真对照，2026-12-06',
        '本报告只描述已完成的experiments；不将阶段结果称为整个毕业设计完成。',
        '',f'新增拟合/独立验证执行目录 {len(collected)} 个；新冻结测试执行目录 {len(rows)} 个。',
        '同一种子下三种方法是配对比较，不计为三个独立环境样本。',
        f"新增物理成功 {report['new_successes']}，物理失败 {report['new_failures']}；全部保留logs、原始传感、请求电机指令、实际施加力矩、图像和视频。",'',
        '方法：冻结原 H-JEPA/平坦视觉编码器，训练与准备姿态、滚动脚底 WBC 对齐的24维动作条件未来预测；',
        '输入过去0.16秒观测，预测0.96秒和3.2秒未来潜变量及40维可观测状态；下一次未知决策之后的目标截断，失败不补帧。',
        '动作开始前选择跨越或绕行；绕行时每次稳定双支撑后重新预测并选择下一步长度；原有接触、电机、倾角检查保留。',
        '预测未来观测是自监督，成功/失败标签不进入预测损失。已有真机数据只辅助共享关节/陀螺仪/接触编码器；配有同预算纯仿真对照。',
        '三组随机种子是新读出层初始化，原视觉父模型种子均为42，不能描述成三个完整模型独立训练。','',
        '容量匹配指新训练的预测头与共享辅助模块；分层与平坦的冻结父编码器结构不同，不能说整网总参数预算完全相同。','',
        '冻结测试统计：']
    for m,g in groups.items():lines.append(f"  {m}: 成功 {g['successes']}/{g['trials']}，其中连续多次学习重规划成功 {g['qualified_continuous_replanning_successes']}")
    for m,c in comparisons.items():lines.append(f"  H 对 {m}: 胜{c['wins']} / 负{c['losses']} / 平{c['ties']}；配对精确双侧 p={c['exact_two_sided_p']:.6g}")
    lines += ['',f"是否已证明 H 优于强规则：{report['H_advantage_over_strong_rule_proven']}",
        '无论结果是否支持假设，都不能降低规则基线、删失败或更改成功条件来制造优势。',
        '0.96秒精度门槛主要覆盖抬脚前转移；3.2秒误差需结合完整/截断窗口数量看，不能据此声称所有轨迹都预测成功。',
        '新形状均未进入本轮拟合，但此前在项目中探索过，不是研究全过程从未见过的全新形状。',
        '未证明更广的形状/动力学泛化；没有真机部署资格结论。',
        '新跨越分支训练采集未成功的事实保留；旧控制器成功不能代替新闭环跨越成功。',
        '', '最终交付权重：'+str(a.models.resolve()),'原始冻结物理experiments：'+str(a.study.resolve()),
        '自行训练和运行：项目根目录《training_usage_20261206.txt》。']
    if candidate_family in ('capture_launch_margin_grid_v1','event_capture_grid_v1','robust_event_capture_grid_v2'):
        lines=[s.replace('重新预测并选择下一步长度','重新预测并选择4/6.5/8cm捕获偏置，步长固定4cm') for s in lines]
        lines += ['', '本轮强规则也已使用13cm站距的几何中点6.5cm捕获偏置，不继续使用之前已知不稳的4cm偏置充当弱基线。']
    if candidate_family in ('event_capture_grid_v1','robust_event_capture_grid_v2'):
        report['fine_gate_scope']='Initial and remaining-phase windows are mixed; inspect phase-specific validation; physical qualification is independent'
        write(out/'report.json',report)
        lines += ['事件重规划：双支撑等待时在未来支撑集合内部重新选择捕获目标；完成阶段在动作中编码为零时长。',
            '周期起点使用3.2秒粗预测；中途重规划仅使用已训练的0.96秒细预测，不使用跨过下一未知决策的粗预测。',
            '1mm侧向与3mm前后起脚门槛、接触/电机/倾角保护均保留；规则、平坦、分层方法共享相同可行候选集合。']
    if candidate_family=='robust_event_capture_grid_v2':
        report['analytic_shield_contribution']='All methods share terminal lateral margins5.5–8.5cm and the known sole footprint with12mm fore-aft inset; viability-triggered progress cannot be attributed solely to JEPA'
        write(out/'report.json',report)
        lines += ['修订版要求未来捕获点位于侧向5.5–8.5cm的较居中支撑区域，前后取已知脚底轮廓内缩12mm；未放宽原起脚门槛。',
            '解析可行性筛选由三种方法共享；它对执行成功的贡献必须单列，不能全部归因于世界模型。',
            '模型对已知候选动作做多时间尺度预测并在真实观测后重规划；没有实现任意多步未知动作的递归latent搜索。']
    (out/'research_results_20261206.txt').write_text('\n'.join(lines)+'\n')
    files=[p for p in out.iterdir() if p.is_file()]
    write(out/'artifact_manifest.json',dict(sha256={str(p):file_digest(p) for p in files}))
    print(json.dumps(dict(groups=groups,comparisons=comparisons,out=str(out)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
