"""Publish the bounded 07:23 continuation evidence without claiming superiority."""
import datetime,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    protocol=json.loads((T/'late_outcome_frozen_v1/protocol.json').read_text())
    checks={path:hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha for path,sha in protocol['frozen_sha256'].items()}
    if not all(checks.values()):raise ValueError('New experiment source integrity failed')
    old=json.loads((T/'late_v4_validation/protocol.json').read_text())
    default_checks={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in old['source_sha256'].items()}
    if not all(default_checks.values()):raise ValueError('Previously validated default was modified')
    for script in ('bruce_research_inventory.py','bruce_research_report.py'):
        subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT,check=True)
    inventory=json.loads((T/'research_inventory.json').read_text());r=json.loads((T/'late_outcome_frozen_v1/comparison_with_interaction.json').read_text())
    live=json.loads((T/'late_outcome_live_v1/summary.json').read_text());now=datetime.datetime.now().astimezone().isoformat()
    if not live['all_full_trajectories_match'] or not live['all_choices_match']:raise ValueError('Live execution differs from counterfactual branch')
    summary=dict(updated_at=now,new_physical_executions=58,new_successes=24,new_failures=34,
        total_source_runs=inventory['unique_exported_physical_runs'],successes=inventory['unique_success_runs'],failures=inventory['unique_failure_runs'],
        source_integrity=all(checks.values()),validated_default_unchanged=all(default_checks.values()),
        readout_comparison={k:dict(successes=v['successes'],conditions=v['conditions']) for k,v in r['methods'].items()},
        bank_oracle_successes=r['oracle_feasible'],live_successes=live['success_trials'],live_trials=live['trials'],
        live_full_trajectory_equivalence=True,world_model_weights_changed=False,PPO=False,hardware=False,
        default_readout_promoted=False,overall_project_complete=False,research_superiority_established=False)
    if summary['total_source_runs']!=774:raise ValueError('Inventory count differs; inspect before reporting')
    (T/'continuation_0723_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    status=json.loads((T/'project_status.json').read_text());status.update(updated_at=now,active_batches=[],
        status='bounded simulation and paired research studies delivered; learned strategy advantage remains unproven',
        latest_continuation_summary=str(T/'continuation_0723_summary.json'),latest_delivery=str(T/'07时23续作成果与复现.txt'),
        unique_exported_physical_runs=774,unique_success_runs=390,unique_failure_runs=384,
        GPU_currently_available=False,latest_supervised_readout_default_promoted=False)
    for requirement in status['requirements']:
        if requirement['id']=='evaluation':requirement['evidence']+=' 07:23 continuation:16 counterfactual +24 calibration +16new-test +2live replays; H/flat/causal readouts3/8, height rule4/8; no learned advantage.'
        if requirement['id']=='delivery':requirement['evidence']='774 source executions390success384failure, all exported, including58new24success34failure. Raw RGB/proprio/tasks/motor/sensor data, frozen models/readouts/sources, negative comparisons and live equivalence evidence retained.'
    (T/'project_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    text=f'''BRUCE H-JEPA 07:23接续成果（{now}）
本轮仅本地CPU仿真、预测和小型监督读出拟合；没有PPO、没有连接/控制Khadas、没有修改世界模型权重。全部作业已结束，没有后台继续训练。整体研究性能目标未全部建立。

1. 新增58次实际执行，24成功34失败；累计按源运行目录计774次，390成功384失败。配对分支和复现不等于独立样本；统计只有两个新噪声种子簇。
16次同前缀双分支预测诊断：7成功9失败，8父条件中5组两策略结果不同。0.24s模型能区分抬脚，分层左脚底Z误差约1.23mm、单层3.08mm，但其他X指标单层更好。6cm高窄圆/三角障碍已有合格绕行成功，不扩大为50cm宽障碍绕行。
24次箱形校准：9训练父组18样本（7成功）、3验证父组6样本（2成功）；只拟合监督成功读出。原世界模型H88/flat88均不变。16条新测试只评价，不回流拟合。

2. 新独立测试选择结果（8父条件、2噪声种子簇）：
H模型预测+监督读出3/8，flat+读出3/8，因果状态读出3/8，增强状态×策略交互读出3/8，固定绕行3/8，简单高度规则4/8。所有学习读出都选择绕行，没有学会依条件切换。事后可行选项上界5/8，不是可部署策略。
增强因果基线在测试运行中、读取比较之前单独冻结，85维，对照模型84维；没有用测试标签拟合或挑参数，仍需明确它是追加对照。新H读出用L1预测，没有top-down评分，不拿它证明分层规划收益。所有头未获概率校准。
另两个预声明在线闭环仿真（round4/6cm，seed28001）均完成真实绕行并站稳3秒；动作前评分、接触反馈和WBC实际执行，完整状态/任务/电机指令/施加力矩与对应库分支逐项一致。这证明接入可执行，不增加独立泛化条件，也不推翻3/8负面结果。新监督读出不提升为默认方案。

3. 长时评价读出问题
原0.96s单层诊断线性探针外推到不可能倾角，原报告和数组保留。另用既有训练集观测状态读出+URDF做事后诊断，没有拟合测试：大数值消失，单层足端预测优于分层。不能把错误探针制造的大误差宣称为分层优势。见late_counterfactual_bank_v1/readout_diagnosis/report.json。

4. 复现已运行的监督闭环（纯仿真，输出目录必须新建）：
  cd {ROOT}
  /home/user/miniconda3/envs/nudt/bin/python scripts/data/bruce/run_late_learned_strategy_sim.py --arguments output/bruce_hjepa_thesis_20261204/late_outcome_live_v1/round_h06_s28001_arguments.json --out output/my_late_readout_round6 --method hjepa
默认已验证入口仍为scripts/bruce_hjepa_sim.py；它的v4控制/模型源码哈希未变。宽50×厚5×高4cm跨越，以及10cm宽偏置4cm绕行有此前6/6限定核对；不承诺任意随机种子、形状、宽度都成功。
查看当前索引：python3 scripts/bruce_research_cli.py status
主要索引：research_inventory.json、evaluation_video_index.json、研究证据与复现记录.txt、continuation_0723_summary.json。新文件的evaluation分区禁止回流训练；校准24条仅用于监督读出，训练/验证父组记录在卡片中。后续新实验使用新的协议、目录和测试种子，不能用本轮test反复选参数。

5. 真实剩余缺口
当前可靠性不足来自完整落地/回稳风险没有被短时预测可靠表达；继续增加相同抬脚轨迹或给结果头换名字不能解决这个问题。下一阶段应在训练分组内改进落地/失稳时域预测和校准，保持同数据/同低层对照，再用新的冻结测试评价。8cm、居中50cm宽障碍绕行、分层额外收益及真机标定仍未解决。
当前GPU不可用：已加载驱动580.178.04，用户库580.196.07，CUDA804/NVML版本不匹配。本轮CPU工作已完成，未重启/升级/修改驱动。后续GPU续训前需恢复匹配驱动并重新核验；这不是H-JEPA不能运行在该Linux内核的结论。历史GPU训练证据仍保留。
'''
    (T/'07时23续作成果与复现.txt').write_text(text)
    overview=f'''BRUCE H-JEPA 当前工作总览（{now}）
实际工作目录：{ROOT}
当前交付：{T/'07时23续作成果与复现.txt'}
07:23自动接续已执行，新增58次24成功34失败，合计774源执行390成功384失败。成功失败原始日志、视频、RGB、本体/任务/电机/物理数据均导出保留。所有本轮有界进程已结束，没有后台训练。没有PPO、没有SSH/真机动作。
默认仍是scripts/bruce_hjepa_sim.py的v4限定仿真；原6/6核对代码和H88权重未改变。新的监督风险读出没有提升为默认配置。
新16反事实分支证明相同前缀下不同策略结果可不同，模型短时预测有动作区分；旧长时几何探针异常已另做不拟合的状态几何读出诊断，不能把探针异常当分层优势。
新24box校准（18train/6val）固定配方拟合监督成功读出，世界模型不训练；冻结后16新round/tri测试：H/flat/当前状态/增强交互读出均3/8，固定绕行3/8，高度规则4/8，事后可行上界5/8。所有学习读出仍选绕行，未证明条件性策略选择优势。2条预声明在线闭环仿真2/2成功，且全轨迹与库对应分支一致；这是执行核验，不是额外独立泛化统计。
研究目标仍未全部建立：分层额外收益、完整落地风险预测、高障碍/居中宽梁绕行、实机质量/惯量/接触/相机标定。不能把阶段性交付说成硕士目标验收完成。
GPU当前驱动/用户库178.04/196.07不匹配，CUDA不可用，新工作在CPU完成。未改驱动或重启；历史GPU训练真实但不能冒称当前GPU可用。下一次大规模训练前先核验该环境问题。
详细证据：continuation_0723_summary.json、late_counterfactual_bank_v1/statistics.json与readout_diagnosis、late_outcome_frozen_v1/{'{protocol.json,readout_fit.json,comparison_with_interaction.json}'}、late_outcome_live_v1/summary.json、research_inventory.json、研究证据与复现记录.txt。
'''
    (T/'当前工作总览_20261205.txt').write_text(overview)
    record=ROOT/'BRUCE越障_接续记录.txt';prior=record.read_text()
    record.write_text(f'''最新接续（{now}，07:23心跳本轮已完成）
本轮全部有界单位已结束，无后台任务。未接硬件/未PPO/世界模型未改权重。成果见07时23续作成果与复现.txt和当前工作总览_20261205.txt。
新增58次24S34F，累计774源执行390S384F；四新数据卡片已导出。新16反事实诊断5/8父组两策略结果不同。新24校准18train/6val只拟合监督头；冻结后新16测试H/flat/causal/interaction均3/8，height_rule4/8，oracle5/8，所有学习头仍选绕行，不能宣称泛化/分层优势。另2预声明在线H监督读出均绕行成功，全状态/任务/电机/实际力矩与选定库分支完全一致，属于复现不增加独立条件。
新头不推广默认。原v4入口和6/6的控制/权重哈希不变。0.96s旧flat几何探针严重外推，保留原数据，readout_diagnosis中用已有观察状态读出+URDF诊断后flat更好；不可拿坏探针构造H优势。
GPU当前不可用：内核NVIDIA580.178.04 vs用户库580.196.07，不匹配；CUDA804/NVML错误，详见runtime_environment_0723.json。本轮CPU继续完成，未重启/改驱动。后续若需GPU训练要先恢复匹配环境，不编造“内核不支持H-JEPA”。
继续研究应针对落地/失稳的可靠前瞻，而不是重复换结果头或在当前test上扫参数。新实验新协议新测试组；8cm、宽梁绕行、H额外收益和实机标定仍开放。所有失败保留，不能声称整体完成。

'''+prior)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['H forecast\n+ head','Flat forecast\n+ head','Causal\nstate','Causal\ninteraction','Always\nbypass','Height\nrule']
    keys=['hierarchy','flat','causal_only','causal_interaction','always_bypass','height_rule']
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(names,[r['methods'][k]['successes'] for k in keys],color=['#2862a5','#6aa2c8','#879292','#879292','#c0a278','#c97935'])
    ax.axhline(r['oracle_feasible'],ls='--',color='#555',label='Oracle feasible options (not a policy)');ax.set_ylim(0,8)
    ax.set_ylabel('Successful parent conditions / 8');ax.set_title('Frozen readout comparison: 2 noise-seed clusters\nCounterfactual bank selection; no learned/hierarchy advantage established');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(T/'late_outcome_frozen_v1/comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
