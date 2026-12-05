"""Archive all late-selector developments, including failed controller ideas."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from export_native_crossing_hjepa import export


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--export',action='store_true');a=p.parse_args();root=a.root.resolve()
    groups={'late_shared_prototypes':[root/x for x in ('late_shared_cross','late_shared_bypass','late_shared_hjepa')]}
    for name in ('late_shared_shape_validation','late_terminal_contact_recovery','late_second_swing_040','late_exponential_capture',
                 'late_vertical_hold','late_capture_margin012','late_v3_new_seed_validation','late_contact_establishment',
                 'late_motion_gate_check','late_cross_alternative_check','late_v4_validation'):
        groups[name]=sorted(f.parent for f in (root/name).glob('*/result.json'))
    runs=[];rows=[];stages={}
    for stage,paths in groups.items():
        good=0
        for path in paths:
            result=json.loads((path/'result.json').read_text())
            if result['outcome'] in ('software_error','interrupted'):raise ValueError('Software/incomplete run cannot be physical failure: '+str(path))
            good+=int(result['success']);runs.append(path)
            rows.append(dict(stage=stage,run=str(path),success=result['success'],outcome=result['outcome'],
                strategy=result['strategy']['type'],qualified_bypass=result['strategy'].get('qualified_bypass'),
                video=str(path/'execution.mp4'),metrics=result['metrics']))
        stages[stage]=dict(trials=len(paths),successes=good)
    if len(runs)!=33:raise ValueError('Expected exactly33 declared development/validation executions')
    final=root/'late_v4_validation';protocol=json.loads((final/'protocol.json').read_text())
    checks={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in protocol['source_sha256'].items()}
    if not all(checks.values()):raise ValueError('Final-profile source changed during verification')
    parent=json.loads((root/'typed_multistrategy_frozen_v1/protocol.json').read_text())
    checkpoint=root/'models/multistrategy_hierarchy/l3_seed42/last.pt'
    checkpoint_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if parent['frozen_sha256'][str(checkpoint)]!=checkpoint_sha:raise ValueError('Frozen model changed after original40 trials')
    report=dict(stages=stages,runs=rows,source_integrity=checks,model_sha256=checkpoint_sha,
        model_unchanged_since_original40=True,final_profile_new_seed_conditions=3,final_profile_regressions=3,
        final_profile_successes=stages['late_v4_validation']['successes'],
        counterfactual_prediction_evidence=str(root/'late_counterfactual_forecast_audit.json'),
        limitations=['6 final cases share only3 noise seeds; not a population success probability',
            'Original40-case analytic ablation matched all8 H-JEPA trajectories; hierarchy superiority unproven',
            'No hardware or real-time qualification; narrow bypass only',
            'Old v3 evaluations were inspected during later development; do not call them untouched final tests'])
    (root/'late_profile_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if a.export:
        data=root/'dataset/evaluation_late_profiles_33.h5';export(runs,data,allowed_strategies=('cross','bypass'))
        card=data.with_suffix('.json');meta=json.loads(card.read_text())
        meta.update(partition='evaluation_only_do_not_train; development ablations and explicitly labeled final-profile checks',
            chronological_stage_roles={k:('3new_seed+3regression;see protocol' if k=='late_v4_validation' else 'development; inspected before final profile') for k in stages},
            profile_notes={'late_exponential_capture':'v1 measured-stop vertical reference','late_vertical_hold':'v2 planned-hold vertical ablation; failed',
                'late_capture_margin012':'measured-stop+12mm capture margin; earlier matched-development success',
                'late_contact_establishment':'3mm unloaded-foot press; failed;disabled by default',
                'late_motion_gate_check':'motion-aware pre-balance gravity update; matched failures became successes',
                'late_v4_validation':'late choice+motion-aware IMU+12mm margin+exponential measured-stop; no crouch or foot press'})
        card.write_text(json.dumps(meta,indent=2)+'\n')
    text='''本轮成果与运行说明（2026年12月5日）
已跑通的范围：MuJoCo无臂BRUCE，50cm宽×5cm厚×4cm高横梁跨越，以及10cm宽、偏置13.5cm的窄障碍绕行。执行中没有基座外力、固定机身或位姿回放，电机和倾角限制保持生效。
最终配置：重心转移使用共同前缀，临近第一脚抬起才选择方案；H-JEPA预测里包含真实摆腿阶段；准备阶段也做运动状态判断，避免把加速度当重力倾斜；落地采用指数刹停和12mm捕获裕量。失败的下蹲、足部下压、缩短步时、强制垂直保持实验都保留，不作为默认配置。
最后6次：3个新种子条件+3个回归条件，全部完整通过且连续站稳3秒。此前同条件2次失败开启运动感知后也通过，但属于开发证据，不能一起冒充未触碰最终测试。六次样本不足以声称普遍高成功率。

自己运行（只跑仿真，输出目录必须是新的）：
  cd /home/user/桌面/H-JEPA/H-JEPA-main
  python3 scripts/bruce_hjepa_sim.py --family box --height .04 --depth .05 --width .5 --seed 25003 --out output/my_wide_crossing
窄斜梁绕行：
  python3 scripts/bruce_hjepa_sim.py --family skew --height .04 --depth .05 --width .1 --offset-y -.135 --seed 25003 --out output/my_narrow_bypass
默认分层H-JEPA；--controller flat或fixed可作对照。--dry-run显示配置。脚本自动使用nudt环境，不连接Khadas。

数据与证据：dataset/下含对齐RGB、本体、130维任务动作、300维原始电机请求、传感器和物理诊断、成功/失败标签及源哈希；evaluation开头文件禁止回流训练。最终视频在late_v4_validation/各案例/execution.mp4，同目录保留trace.npz和result.json。完整索引为research_inventory.json、late_profile_summary.json。
模型没有再扩大训练：分层和单层仅各追加3轮，总计88轮。没有PPO。修正决策时刻后，一个同前缀双分支诊断中，抬脚高度差预测约18mm、实际约22mm；移动脚高度RMSE约2.5/0.7mm，恒速外推约20/12mm。这只是一个训练初始条件下的诊断，不是泛化统计。
必须保留的限制：原40次联合评价中，纯努力代价规则与H-JEPA的8条配对物理轨迹完全一致；目前没有证明分层模型具有额外成功率收益。8cm高条件仍失败，居中50cm宽横梁的绕行未实现。真实电机响应、接触、质量和相机尚未充分标定，不能据此承诺真机成功。
'''
    (root/'本轮成果与运行说明_20261205.txt').write_text(text)
    print(json.dumps(dict(runs=len(runs),final_profile=stages['late_v4_validation'],source_integrity=True,model_unchanged=True),indent=2))


if __name__=='__main__':main()
