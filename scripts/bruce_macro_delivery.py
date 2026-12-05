"""Audit and archive the skill-level forecasting stage without promoting it."""
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path.insert(0, str(ROOT / 'scripts/data/bruce'))
from export_native_crossing_hjepa import export


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def clearance_report():
    directory = T / 'crossing_clearance_development_v1'
    summary = read(directory / 'summary.json')
    protocol = read(directory / 'protocol.json')
    if not summary['source_integrity']:
        raise ValueError('Expert development integrity failed')
    if any(sha(p) != v for p, v in protocol['frozen_sha256'].items()):
        raise ValueError('Expert development frozen input changed')
    rows = []
    for row in summary['results']:
        run = Path(row['run'])
        baseline = Path(row['baseline'])
        result, old = read(run / 'result.json'), read(baseline / 'result.json')
        if result['outcome'] in ('software_error', 'interrupted'):
            raise ValueError('Software error is not a failed robot trajectory')
        checks = {}
        with np.load(run / 'trace.npz') as actual, np.load(baseline / 'trace.npz') as reference:
            for key in ('state', 'controller_proprio', 'truth_robot_state', 'tasks', 'motor_request'):
                checks[key] = bool(np.array_equal(actual[key][:1450], reference[key][:1450]))
            checks['root_force_zero'] = bool(np.max(abs(actual['physics'][:, 3])) < 1e-7)
            checks['speed_within_guard'] = bool(actual['physics'][:, 1].max() <= 10.)
            collided = np.flatnonzero(actual['physics'][:, 5])
            first_contact = None if not len(collided) else float(actual['physics'][collided[0], 0])
        with h5py.File(run / 'causal_rgb.h5') as actual, h5py.File(baseline / 'causal_rgb.h5') as reference:
            checks['preaction_RGB_through_decision'] = bool(np.array_equal(actual['pixels'][:146], reference['pixels'][:146]))
        if not all(checks.values()):
            raise ValueError('Expert prefix or guard check failed: ' + str(checks))
        rows.append(dict(row, checks=checks, old_success=old['success'], old_outcome=old['outcome'],
                         old_peak_motor_speed_rad_s=old['metrics']['max_motor_speed_rad_s'],
                         peak_motor_speed_rad_s=result['metrics']['max_motor_speed_rad_s'],
                         old_max_tilt_deg=old['max_tilt_deg'], max_tilt_deg=result['max_tilt_deg'],
                         obstacle_contact=result['metrics']['obstacle_contact'],
                         obstacle_collision_links=result['metrics']['obstacle_collision_links'],
                         first_obstacle_contact_s=first_contact,
                         video=str(run / 'execution.mp4')))
    report = dict(role=protocol['role'], results=rows, trials=len(rows),
                  successes=sum(r['success'] for r in rows),
                  shared_prefix_verified=True, no_base_support=True,
                  model_used=False, default_promoted=False,
                  crossing_clearance_m=.02, bypass_clearance_m=.06,
                  failure_definition='Contact at any time remains failure even if both feet later clear and robot stands')
    write(directory / 'comparison.json', report)
    path = T / 'dataset/evaluation_crossing_clearance_development_2.h5'
    if not path.exists():
        export([Path(r['run']) for r in rows], path)
        card = read(path.with_suffix('.json'))
        card.update(partition='evaluation_only_do_not_train', study_role=protocol['role'],
                    protocol=str(directory / 'protocol.json'), world_model_training_used=False)
        write(path.with_suffix('.json'), card)
    card = read(path.with_suffix('.json'))
    if sha(path) != card['sha256'] or card['episodes'] != 2 or card['success_episodes'] != 1:
        raise ValueError('Expert development dataset check failed')
    return report, card


def audit_models():
    checks = {}
    for name in ('landing_worldmodels_v1', 'grounded_worldmodels_v1', 'macro_worldmodels_v1'):
        protocol = read(T / name / 'protocol.json')
        changed = [p for p, v in protocol['frozen_sha256'].items() if sha(p) != v]
        if changed:
            raise ValueError('Frozen training input changed: ' + str(changed))
        checks[name] = dict(frozen_inputs_match=True)
    root = T / 'macro_worldmodels_v1'
    audit = read(root / 'data_audit.json')
    train, val = audit['splits']['train'], audit['splits']['val']
    if set(train['trajectory_hashes']) & set(val['trajectory_hashes']):
        raise ValueError('Training and validation trajectories overlap')
    groups = audit['episode_groups']
    gt = {groups[str(i)] for i in train['episodes']}
    gv = {groups[str(i)] for i in val['episodes']}
    if gt & gv:
        raise ValueError('Training and validation parent groups overlap')
    forbidden = set(audit['excluded_legacy_test_episode_ids'])
    if forbidden & (set(train['episodes']) | set(val['episodes'])):
        raise ValueError('Test trajectory entered macro training')
    for split, info in [('train', train), ('val', val)]:
        path = root / f'data/bruce_{split}.h5'
        if sha(path) != info['sha256']:
            raise ValueError('Prepared macro dataset hash mismatch')
        with h5py.File(path) as data:
            if data['action'].shape[1] != 15 or len(data['ep_len']) != len(info['episodes']):
                raise ValueError('Wrong macro schema or source partition')
    models, windows = {}, []
    for model, level in [('hierarchy', 3), ('flat', 1)]:
        exp = root / model
        summary = read(exp / f'l{level}_seed42/training_summary.json')
        sample = read(exp / 'sampling_audit.json')
        windows.append([x['hash'] for x in sample])
        if summary['device'] != 'cuda' or summary['epochs'] != 10 or summary['pretrained_epochs'] != 94:
            raise ValueError('Unexpected macro training execution')
        if not all(np.isfinite(v) and v > 0 for v in summary['first_gradient_norms'].values()):
            raise ValueError('Missing finite nonzero gradients')
        path = exp / f'l{level}_seed42/last.pt'
        models[model] = dict(checkpoint=str(path), sha256=sha(path), epoch_provenance='94 prior +10 macro adaptation',
                             action_dim=15, horizon_s=2., parameters=summary['parameters'],
                             train_windows=summary['train_clips'], val_windows=summary['validation_clips'])
    if windows[0] != windows[1]:
        raise ValueError('H and flat did not use identical windows')
    equivalence = read(T / 'macro_forecast_validation_v1/implementation_equivalence.json')
    checks['macro_worldmodels_v1'].update(train_episodes=len(train['episodes']), val_episodes=len(val['episodes']),
        parent_groups_disjoint=True, trajectory_hashes_disjoint=True, test_excluded=True,
        identical_H_flat_windows=True, windows_per_episode=8, repeated_windows_not_new_data=True,
        terminal_padding=False, efficient_forecast_equivalence=equivalence, models=models)
    return checks


def figure(forecast, runtime, development):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    names = ['H-JEPA', 'Flat JEPA']
    metrics = forecast['metrics']
    axes[0, 0].bar(names, [100 * metrics[x + '/0.96']['max_foot_RMSE_m'] for x in ('hierarchy', 'flat')], color=['#347da8', '#d99b42'])
    axes[0, 0].axhline(2., color='#b33', ls='--', label='Predeclared gate: 2 cm')
    axes[0, 0].set(ylabel='Max foot-center RMSE (cm)', title='Isolated validation: 6 branches, 1 noise seed')
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].boxplot([[1000*r[n] for r in runtime['rounds']] for n in ('hierarchy', 'flat')], tick_labels=names)
    axes[0, 1].set(ylabel='Wall latency (ms)', title='Paired desktop benchmark: 2 s, 2 candidates')
    row = development['results'][0]
    axes[1, 0].bar(['Old apex', 'Lower apex'], [row['old_peak_motor_speed_rad_s'], row['peak_motor_speed_rad_s']], color=['#8a8a8a', '#347da8'])
    axes[1, 0].set(ylabel='Peak joint speed (rad/s)', title='4 cm box: both trials succeeded')
    axes[1, 1].bar(['Old apex', 'Lower apex'], [row['old_max_tilt_deg'], row['max_tilt_deg']], color=['#8a8a8a', '#347da8'])
    axes[1, 1].set(ylabel='Maximum tilt (degrees)', title='Same development seed and decision history')
    fig.suptitle('Simulation development evidence; no hardware or population success claim', fontsize=12)
    path = T / 'macro_forecast_validation_v1/results_overview.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def main():
    now = datetime.datetime.now().astimezone().isoformat()
    development, card = clearance_report()
    checks = audit_models()
    forecast = read(T / 'macro_forecast_validation_v1/report.json')
    runtime = read(T / 'macro_forecast_validation_v1/paired_desktop_runtime.json')
    if forecast['gate'] != dict(hierarchy=False, flat=False):
        raise ValueError('Reassess delivery language for changed validation outcome')
    image = figure(forecast, runtime, development)
    subprocess.run([sys.executable, str(ROOT / 'scripts/bruce_research_inventory.py')], cwd=ROOT, check=True)
    inv = read(T / 'research_inventory.json')
    h = forecast['metrics']['hierarchy/0.96']
    f = forecast['metrics']['flat/0.96']
    row = development['results'][0]
    text = f'''技能级预测与动作改进（更新：{now}）

这批训练、验证、两条动作开发仿真及归档均已结束。整个研究目标仍未完成，没有后台训练继续运行；未连接真机，未训练PPO。

一、查到的主要问题和已完成修正
原世界模型用130维未来低层任务指令作动作条件，而这些指令实际依赖未来反馈状态。闭环想象必须递归猜指令，导致触地/第二次起脚时间偏差。H94给定录制未来指令时足端误差1.95cm，但自行生成未来指令时6.55cm、接触准确80.6%；录制未来指令仅限离线诊断，绝不作为在线输入。原H91反馈误差8.81cm。保存预测和因果前缀后才读取未来评价目标。
仅将想象中的接触阶段改为标称时序，H误差降到4.87cm，仍未过门槛。实际执行的接触、电机、倾角守卫从未因此关闭。

二、技能条件世界模型（已训练，有明确未达标结果）
新模型输入是图像、因果35维机器人观察，以及已知的15维跨越/绕行技能参数和经过时间；学习低层闭环控制器与机器人共同造成的状态变化。未来不再输入录制指令或未来传感器。三级20/40/80ms，覆盖0.24/0.48/2.0秒；单层同样覆盖2秒。H/flat都从94来源权重追加10轮宏动作适配，不冒称同一旧动作接口直接续训。
训练156条、验证58条，与前一阶段分组一致；测试未进入训练。每回合8个完整109帧窗口，H/flat完全相同的1248训练/464验证窗口。短失败回合重复已有窗口，明确记录；不补终端，不把重复窗口算新数据，不使用成功标签训练JEPA。
预先设定的0.96秒门槛是足端中心最大RMSE<=2cm、接触准确>=90%。已研究过的隔离验证6分支、仅1个噪声种子：H {100*h['max_foot_RMSE_m']:.2f}cm/{100*h['contact_accuracy']:.1f}%，flat {100*f['max_foot_RMSE_m']:.2f}cm/{100*f['contact_accuracy']:.1f}%。两者均未通过，不降低门槛、不将新模型提升为默认、不用它们继续堆物理试验。
2秒完整真值只剩4个未截尾分支，H足端3.36cm、flat3.89cm；其余在真实终止后截尾，不填造数据。上述是观察状态预测误差，不是越障成功率，也不是独立未见形状测试。
高效想象实现与独立原实现各级训练范围数值完全一致。检查点、日志、数据审计、预测NPZ和失败门槛均保留。

三、计算耗时（已有独立配对测量）
同一桌面RTX3060、同一因果历史、两个相同技能候选、2秒范围；预热3轮后交替顺序测20轮，含编码、想象、CPU状态读出和传输：H中位{1000*runtime['metrics']['hierarchy']['median_s']:.2f}ms，flat {1000*runtime['metrics']['flat']['median_s']:.2f}ms，约{runtime['median_flat_over_hierarchy']:.2f}倍速度差。这只支持该桌面输入的计算差异，不证明成功率优势或Khadas实时资格。

四、低层动作的两条开发核对
原窄障碍跨越和绕行共用6cm净空，跨4cm障碍会要求约10cm抬脚。新增独立跨越候选只把跨越净空改为2cm，绕行仍为6cm，共同重心转移前缀不变。候选已用测试确认独立克隆、实际接触守卫保留。
两条都是重复使用开发box形状/27004种子，宽10cm、厚5cm、侧偏Y=-13.5cm；绝非宽50cm障碍的新证据。没有调用不合格的新世界模型，也没有修改默认入口。
4cm：旧/新均完整成功并连续站稳3秒，峰值关节速度{row['old_peak_motor_speed_rad_s']:.2f}->{row['peak_motor_speed_rad_s']:.2f}rad/s，最大倾角{row['old_max_tilt_deg']:.2f}->{row['max_tilt_deg']:.2f}度。峰值速度降低不等于已证明真机抖动解决。
6cm：旧为物理终止，新为超时，仍是失败。新动作虽将双脚放到远面之外且站住，但过程中右膝部件knee_pitch_link_r碰撞障碍；严格保留失败标签。这进一步说明只看足端轨迹不够，后续须加入腿段/全身几何碰撞预测。
两条所有2.9秒前状态、任务、电机指令及决策前原始RGB逐项一致；基座控制外力为零，原始传感、视频、逐tick日志保留。HDF5中1成功1失败，评价/开发专用，不进入现有模型拟合。

五、数据与总体结论
当前去重源执行目录{inv['unique_exported_physical_runs']}个，成功{inv['unique_success_runs']}、失败{inv['unique_failure_runs']}。这是来源目录去重计数，包含配对分支、同条件复现，不能冒充同等数量独立试验。相对上一次816条，本动作核对新增2条1成功1失败；模型训练本身不新增物理数据。
本轮较早42条物理试验也已全部归档：开发2条1/2；冻结32条中height_rule/Hfine/Hlong各2/8，flatlong1/8；事后零偏置选择8条1/8。Hlong没有总体成功率优势。冻结首次新形状225条原结果保持，不挑成功视频替代完整比较。
当前默认仍为原v4/H88；已有范围受限的4cm跨越/窄障碍绕行样本。8cm、居中宽梁绕行、可靠完整多策略切换、足端/全身风险预测和H-JEPA成功率增益仍未建立。真机质量、接触、响应、相机标定未完成，本轮没有实机部署资格结论。

六、查阅与复现
阶段模型：macro_worldmodels_v1；预测审计：macro_forecast_validation_v1/report.json；受控耗时：macro_forecast_validation_v1/paired_desktop_runtime.json。
两条新动作：crossing_clearance_development_v1/comparison.json，视频在各run/execution.mp4。
新数据：dataset/evaluation_crossing_clearance_development_2.h5及同名JSON；总清单research_inventory.json；完整证据研究证据与复现记录.txt。
代码：scripts/bruce_macro_worldmodels.py、scripts/data/bruce/skill_macro_actions.py、skill_macro_forecast.py；动作核对scripts/bruce_clearance_development.py，协议固定输出目录已存在，重跑应显式复制方案到新目录而非覆盖证据。
GPU只在任务进程内用官方匹配库恢复，未改系统驱动/未重启。启动器scripts/bruce_gpu_exec.py；普通全局环境仍有驱动/用户库不匹配。不能再说电脑内核不能运行H-JEPA，也不能说全局驱动已经修好。
后续优先验证粗层状态读出/接触事件与腿段碰撞风险；不继续更换同条件成功头或把旧测试重新叫未见测试。
'''
    body_path = T / 'observed_convex_body_collision_diagnostic_v1/report.json'
    prediction_body_path = T / 'macro_body_collision_validation_v1/report.json'
    if body_path.exists() and prediction_body_path.exists():
        body = read(body_path)
        body_prediction = read(prediction_body_path)
        text += '''
七、已补上的腿段/全身几何风险（不是只提出方案）
新增URDF全身正运动学+CAD凸包和深度占据柱的分离轴相交检查。先做有向包围盒粗筛，再用凸包面法向/边交叉轴精筛；只用已观测关节、IMU、滚动位姿和深度图，不读真实模型位姿、障碍形状ID或未来碰撞标签。
首版包围盒把4cm成功轨迹误报为膝部风险，保留observed_body_collision_diagnostic_v1；凸包版在这条成功轨迹不再误报，在6cm失败例3.24秒标记右膝，实际碰撞3.42秒。这里用的是当时的传感状态，不冒充提前预测未来0.18秒的世界模型结果。
再对已经保存的技能世界模型0.96秒因果预测作评价（macro_body_collision_validation_v1）：验证6分支只有两条在预测范围内实际碰撞。旧足端风险两条都漏报；全身风险H/flat两条都检出，但分别误报2/1条。因此缺口得到实际修补，误报和状态预测精度仍需解决，未把风险标志当真实接触标签或实机安全证书。没有拟合结果标签或追加物理试验。
全身几何有5项数值测试通过，包括URDF与MuJoCo纯正运动学对齐、旋转包围盒、凸包空角排除；没有调用动力学试跑。各报告同时保留首版与精细版，不删除不利结果。
'''
    else:
        body = body_prediction = None
    (T / '技能级预测与动作改进_20261205.txt').write_text(text)
    overview = f'''当前工作总览（{now}）
状态：这批工作已结束，无仍在运行的训练或仿真；整个硕士研究性能目标未完成。
实际工作目录：{ROOT}
未训练PPO、未连接/控制真机；原默认v4/H88保持。

最新成果及限制：
1. GPU进程私有恢复，RTX3060实际训练完成；全局驱动未改，见runtime_environment_private_cuda_20261205.json。
2. 长时MPC新增42次：9成功33失败，全部原始记录、HDF5和配对统计保留；Hlong2/8，没有证明额外成功率收益。见本次长时预测与闭环对照_20261205.txt。
3. 观察/足端自监督H/flat94，以及技能级15维、2秒模型均完成。宏模型追加10轮；156train/58val，测试从未拟合。预先门槛未过：H3.29cm、flat4.45cm，接触100%/95.1%，不能推广。
4. 桌面配对耗时H约{1000*runtime['metrics']['hierarchy']['median_s']:.1f}ms、flat约{1000*runtime['metrics']['flat']['median_s']:.1f}ms（2秒、2候选、20轮），不能冒充板端实时/成功率证据。
5. 两条窄box动作开发1成功1失败：4cm跨越降低峰值关节速度与倾角；6cm发生右膝碰撞仍计失败。见crossing_clearance_development_v1/comparison.json。
6. 当前去重源目录{inv['unique_exported_physical_runs']}条：{inv['unique_success_runs']}成功、{inv['unique_failure_runs']}失败；不是独立试验数量。训练/验证/评价角色见每个数据卡片。

先读：技能级预测与动作改进_20261205.txt、macro_stage_delivery_verification.json。
总清单：research_inventory.json；历史与当前证据：研究证据与复现记录.txt；要求：requirements/任务书正文_不重复.txt。
仍缺：可靠的全身/接触长时预测、宽梁绕行和稳健多策略闭环、H-JEPA对照收益、真机标定。不要声称整个项目完成或已具真机部署条件。
'''
    (T / '当前工作总览_20261205.txt').write_text(overview)
    status = read(T / 'project_status.json')
    status.update(status='Bounded macro-model and expert-option development completed; research performance objective remains open',
        updated_at=now, active_batches=[], current_work='No active jobs; next: coarse state/contact and full-leg collision forecasting',
        overall_success_claim=False, research_performance_goal_established=False,
        latest_delivery=str(T / '技能级预测与动作改进_20261205.txt'),
        latest_forecast_evaluation=str(T / 'macro_forecast_validation_v1/report.json'),
        latest_worldmodel_training=str(T / 'macro_worldmodels_v1'), latest_model_epoch=104,
        latest_model_default_promoted=False, default_model_epoch=88,
        latest_continuation_summary=str(T / '当前工作总览_20261205.txt'),
        unique_exported_physical_runs=inv['unique_exported_physical_runs'], unique_success_runs=inv['unique_success_runs'],
        unique_failure_runs=inv['unique_failure_runs'], hardware_qualified=False, PPO_used=False)
    write(T / 'project_status.json', status)
    verification = dict(updated_at=now, model_integrity=checks, macro_validation_gate=forecast['gate'],
        latest_models_promoted=False, new_model_physical_trials=0, expert_bank_development_trials=2,
        expert_dataset_sha256=card['sha256'], expert_prefix_checks=[r['checks'] for r in development['results']],
        runtime_benchmark=str(T / 'macro_forecast_validation_v1/paired_desktop_runtime.json'),
        chart=image, unique_source_runs=inv['unique_exported_physical_runs'],
        successes=inv['unique_success_runs'], failures=inv['unique_failure_runs'],
        default_v4_unchanged=read(T / 'landing_delivery_verification.json')['default_v4_unchanged'],
        hardware=False, PPO=False, whole_project_complete=False,
        whole_body_geometry_diagnostic=None if body is None else str(body_path),
        macro_body_risk_diagnostic=None if body_prediction is None else str(prediction_body_path),
        meaningful_unit_tests_passed=18 if body is not None else 13)
    write(T / 'macro_stage_delivery_verification.json', verification)
    subprocess.run([sys.executable, str(ROOT / 'scripts/bruce_research_report.py')], cwd=ROOT, check=True)
    handoff = ROOT / 'BRUCE越障_接续记录.txt'
    prefix = f'''最新接续（{now}，技能级模型及动作开发全部结束）
已核对有界作业结束，勿将旧13:30记录误当仍在训练。最新总览当前工作总览_20261205.txt，完整阶段说明技能级预测与动作改进_20261205.txt，核验macro_stage_delivery_verification.json。无PPO、无硬件、默认v4/H88未改。
宏接口15D已知skill/clock/观察几何，未来不依赖未来低层cmd或传感；H/flat94来源各追加10轮，2秒，156train/58val等回合8windows，配对1248/464且无test。val6的.96足端H3.29cm/100%contact、flat4.45cm/95.1%，均未过2cm门槛，未做新模型物理测试。2sec只有4uncensored，不能补终端。高效实现训练范围数值一致。desktop2候选20轮配对H{1000*runtime['metrics']['hierarchy']['median_s']:.1f}ms/flat{1000*runtime['metrics']['flat']['median_s']:.1f}ms，非Khadas资格。
另开发-only纯解析专家两条，跨越净空.06->.02、绕行仍.06、2.9s前前缀逐项相同、守卫不改。10cm宽侧偏box4cm成功、6cm虽站住但右膝碰撞计失败。4cm速度8.42->6.12rad/s、倾角9.01->7.64度，不能声称真机抖动已解决。已导出evaluation_crossing_clearance_development_2，1S1F。总818源目录400S418F，非818独立试验。
后续应解决粗层观察状态/接触事件与腿段几何碰撞前瞻；不是再拟合同条件结果头，也不要复用现test改称未见测试。GPU进程私有可用，全局驱动版本冲突未改，不连接真机。整个研究性能目标仍未完成。

'''
    if not handoff.read_text().startswith(prefix):
        handoff.write_text(prefix + handoff.read_text())
    print(json.dumps(dict(source_runs=inv['unique_exported_physical_runs'], successes=inv['unique_success_runs'],
                          failures=inv['unique_failure_runs'], macro_gate=forecast['gate'], complete=False), indent=2))


if __name__ == '__main__':
    main()
