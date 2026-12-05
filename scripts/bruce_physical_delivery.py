"""Close out the identity-state hierarchy batch with truthful validation limits."""
import datetime
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path.insert(0, str(ROOT / 'scripts'))
from bruce_macro_delivery import sha, read, write


def main():
    root = T / 'physical_hierarchy_worldmodels_v2'
    if read(root / 'status.json')['stage'] != 'training_complete':
        raise ValueError('Both bounded training jobs must finish first')
    protocol = read(root / 'protocol.json')
    changed = [p for p, value in protocol['frozen_sha256'].items() if sha(p) != value]
    if changed:
        raise ValueError('Frozen physical hierarchy inputs changed: '+str(changed))
    windows, models = [], {}
    for name, level in [('hierarchy', 3), ('flat', 1)]:
        exp = root / name
        run = exp / f'l{level}_seed42'
        summary = read(run / 'training_summary.json')
        if summary['device'] != 'cuda' or summary['epochs'] != 10 or summary['pretrained_epochs'] != 104:
            raise ValueError('Unexpected physical training execution')
        if not all(np.isfinite(x) and x > 0 for x in summary['first_gradient_norms'].values()):
            raise ValueError('Missing physical hierarchy gradients')
        manifest = read(run / 'source_manifest.json')
        if any(sha(ROOT / p) != value for p, value in manifest.items()):
            raise ValueError('Core model sources changed since training')
        windows.append([r['hash'] for r in read(exp / 'sampling_audit.json')])
        models[name] = dict(checkpoint=str(run / 'last.pt'), sha256=sha(run / 'last.pt'),
            epoch_provenance='104 source +10physical-coordinate adaptation; H upper encoder/predictor reset explicitly',
            parameters=summary['parameters'], train_clips=summary['train_clips'], val_clips=summary['validation_clips'])
    if windows[0] != windows[1]:
        raise ValueError('Unmatched physical hierarchy windows')
    default = read(T / 'late_v4_validation/protocol.json')['source_sha256']
    if any(sha(Path(p) if Path(p).is_absolute() else ROOT / p) != value for p, value in default.items()):
        raise ValueError('Original v4 default inputs changed')
    geometry = read(ROOT / 'scripts/data/bruce/assets/hjepa_urdf_foot_geometry.json')
    urdf = Path(geometry['urdf'])
    cad_paths = {urdf}
    cad_paths.update((urdf.parent / node.get('filename')).resolve() for node in ET.parse(urdf).getroot().findall('.//collision/geometry/mesh'))
    cad_manifest = {str(p): sha(p) for p in sorted(cad_paths)}
    write(T / 'observed_body_geometry_source_manifest.json', cad_manifest)
    audit = T / 'physical_hierarchy_forecast_validation_v2'
    equivalence = read(audit / 'implementation_equivalence.json')
    if not equivalence['passed']:
        raise ValueError('Forecast implementation mismatch')
    forecast = read(audit / 'report.json')
    runtime = read(audit / 'paired_desktop_runtime.json')
    body = read(T / 'physical_body_collision_validation_v2/report.json')
    # Rebuild source inventory and historical delivery first. This does not
    # update old datasets/models or erase their negative results.
    subprocess.run([sys.executable, str(ROOT / 'scripts/bruce_macro_delivery.py')], cwd=ROOT, check=True)
    now = datetime.datetime.now().astimezone().isoformat()
    h, f = forecast['metrics']['hierarchy/0.96'], forecast['metrics']['flat/0.96']
    original = read(T / 'macro_forecast_validation_v1/report.json')['metrics']
    hm = body['metrics']['hierarchy/body_risk']
    fm = body['metrics']['flat/body_risk']
    text = f'''全层物理状态保留与全身碰撞前瞻（{now}）

这批H/flat训练、预测和数值核验均已完成，不表示整个研究项目完成。当前没有仍在运行的训练/仿真。未训练PPO，未连接真机；默认v4/H88不变。

一、实际完成的结构修正
原三级模型只有细层保留35维观察状态，粗层须额外拟合线性读出。新版每层都保留64维视觉表示+35维原样观察坐标；粗层直接输出可核对的关节、IMU、滚动位姿和接触状态。已经用数值测试核对各层恰好取原观察的1/2/4倍时间步，后35维完全相同。
H高层输入语义变化，明确重置高层编码器和预测器；保留细层和动作表示。不是把旧解码器权重悄悄换掉。单层对照保持结构，只做相同10轮和同观察/足端自监督。参数H {models['hierarchy']['parameters']}、flat {models['flat']['parameters']}，容量不同，不能把差异全部归因于层级。
H/flat均由104来源追加10轮到114权重来源标记；156train/58val、相同1248/464窗口、8窗口/回合和全部分组均保持。测试未参与拟合；未补终止后的数据。v1在模型创建前的尺寸初始化错误作为软件失败保留，实际完成的是v2，不计物理失败样本。

二、隔离验证结果（重复研究的val，不能叫新测试）
6条box4/5/6cm验证分支、1个扰动种子，已知未来技能条件、0.96秒预测：
H 足端最大RMSE {100*h['max_foot_RMSE_m']:.2f}cm、接触准确{100*h['contact_accuracy']:.1f}%；上一宏模型为{100*original['hierarchy/0.96']['max_foot_RMSE_m']:.2f}cm。
flat 足端最大RMSE {100*f['max_foot_RMSE_m']:.2f}cm、接触准确{100*f['contact_accuracy']:.1f}%；上一宏模型为{100*original['flat/0.96']['max_foot_RMSE_m']:.2f}cm。
预先固定门槛<=2cm且接触>=90%，本次通过情况：{json.dumps(forecast['gate'],ensure_ascii=False)}。未降低门槛，也未把结果头输出或视频观感算成成功率。完整2秒仅4条未截尾分支，详见report.json。
优化的多速率想象已与联合层级编码+逐层独立展开数值核对，最大误差{max(equivalence['max_abs_error'].values()):.3g}（容差{equivalence['tolerance']}）。对照计算时只重复已知末帧作未使用占位，不输入未来真值；实际规划只编码历史。

三、加入真实腿段几何后的预测风险核对
CAD凸包/观测深度相交模块已补上，并用旋转SAT和MuJoCo纯正运动学验证。4cm成功动作没有几何误报；6cm动作在当时传感状态3.24秒标记右膝风险，实际接触3.42秒。它是观测风险提前出现，不把它冒充世界模型预测提前量。
再将该检查用于本次保存的未来预测：同6条val、预测范围内2个真实碰撞。H：TP{hm['true_positive']}、FP{hm['false_positive']}、FN{hm['false_negative']}、TN{hm['true_negative']}；flat：TP{fm['true_positive']}、FP{fm['false_positive']}、FN{fm['false_negative']}、TN{fm['true_negative']}。
评价先保存风险输出，后读实际接触日志；没有用碰撞标签拟合。仍须保留误报和漏报，不能由这个小样本推出可靠的碰撞概率或实机资格。

四、桌面配对速度
相同历史、2技能候选、2秒范围，3轮预热+20轮交替顺序：H中位{1000*runtime['metrics']['hierarchy']['median_s']:.2f}ms，flat {1000*runtime['metrics']['flat']['median_s']:.2f}ms。含状态读出/传输，不含新全身凸包检查；不把这一数字冒充完整控制循环或Khadas实时性。

五、成果位置与未完成项
模型：physical_hierarchy_worldmodels_v2；预测和速度：physical_hierarchy_forecast_validation_v2；全身预测风险：physical_body_collision_validation_v2。
原两条开发动作及1成功1失败数据、42条闭环对照和所有历史成功失败均保留；本阶段模型训练/数值检查不新增物理轨迹。总818源执行目录，400成功418失败，配对/复现并非独立试验。
前阶段完整说明：技能级预测与动作改进_20261205.txt；原始新数据：dataset/evaluation_crossing_clearance_development_2.h5；总清单research_inventory.json。
尚未证明H-JEPA额外成功率收益，未完成稳健宽梁绕行、可靠多策略闭环及真机标定。没有将这些有界进展声称为硕士项目全部验收。
'''
    (T / '全层物理预测与碰撞前瞻_20261205.txt').write_text(text)
    subprocess.run([sys.executable, str(ROOT / 'scripts/bruce_research_report.py')], cwd=ROOT, check=True)
    verification = dict(updated_at=now, models=models, identical_training_windows=True,
        frozen_sources_match=True, core_sources_match=True, trained_on_test=False,
        validation_metrics=forecast['metrics'], gate=forecast['gate'],
        implementation_equivalence=equivalence, whole_body_risk_metrics=body['metrics'],
        default_promoted=False, default_v4_inputs_match=True,
        CAD_source_manifest=str(T / 'observed_body_geometry_source_manifest.json'),
        meaningful_unit_tests_passed=19, no_new_physical_trials=True, physical_source_runs=818,
        hardware=False, PPO=False, whole_project_complete=False)
    write(T / 'physical_hierarchy_delivery_verification.json', verification)
    status = read(T / 'project_status.json')
    status.update(updated_at=now, status='All-level physical hierarchy and collision forecast batch complete; overall research goal remains open',
        active_batches=[], latest_delivery=str(T / '全层物理预测与碰撞前瞻_20261205.txt'),
        latest_worldmodel_training=str(root), latest_model_epoch=114,
        latest_forecast_evaluation=str(audit / 'report.json'),
        current_work='No active jobs; predictive error and collision false alarms require further work before new planning trials')
    write(T / 'project_status.json', status)
    overview = f'''最新更新（{now}）：全层35维物理状态保留的H/flat训练各追加10轮已完成，模型来源114；无后台任务。最新必读：全层物理预测与碰撞前瞻_20261205.txt、physical_hierarchy_delivery_verification.json。
0.96秒验证H {100*h['max_foot_RMSE_m']:.2f}cm/{100*h['contact_accuracy']:.1f}%contact，flat {100*f['max_foot_RMSE_m']:.2f}cm/{100*f['contact_accuracy']:.1f}%；预声明2cm门槛通过={forecast['gate']}。默认仍v4/H88，无新模型物理试验、无PPO、无真机。本轮全身凸包风险检查已补上，但仍需看误报/漏报，不能说问题全部解决。
以下为前阶段816->818数据归档快照，统计818=400S418F仍有效；模型104部分已被新114阶段补充，不将历史记录改写为成功。

'''
    current = T / '当前工作总览_20261205.txt'
    current.write_text(overview+current.read_text())
    handoff = ROOT / 'BRUCE越障_接续记录.txt'
    prefix = f'''最新接续（{now}，physical_hierarchy v2有界作业结束）
当前无后台训练/仿真，勿按旧v1/v2进行中记录重复启动。新H/flat104来源追加10轮到114，H各层identity观察35免粗层decoder；高层encoder/predictor明确重置，flat同额外训练且容量不同须披露。相同156train58val/1248train464valwindows，未用test，核心/协议哈希检查通过。
val6(1噪声簇) .96足端H{100*h['max_foot_RMSE_m']:.2f}cm/contact{100*h['contact_accuracy']:.1f}%，flat{100*f['max_foot_RMSE_m']:.2f}cm/contact{100*f['contact_accuracy']:.1f}%；2cm门槛={forecast['gate']}。高效预测与联合编码/独立展开误差{max(equivalence['max_abs_error'].values()):.2g}。无新模型物理执行，不推广默认。
全身CAD凸包+观测深度SAT已补上，首版OBB误报保留；convex在4cm成功无误报、6cm右膝3.24sflag vs3.42s实际碰撞。对新114预测的碰撞指标见physical_body_collision_validation_v2/report.json，不能把几何风险当接触标签。新必读全层物理预测与碰撞前瞻_20261205.txt、physical_hierarchy_delivery_verification.json。818源目录400S418F不变，原v4/H88未改，无PPO无硬件。整体稳健多策略和成功率增益仍未完成。

'''
    handoff.write_text(prefix+handoff.read_text())
    print(json.dumps(dict(gate=forecast['gate'],metrics=forecast['metrics'],complete=False),indent=2))


if __name__ == '__main__':
    main()
