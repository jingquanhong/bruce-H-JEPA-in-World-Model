"""Finalize the bounded long-state prediction study, preserving negative results."""
import datetime,hashlib,json,subprocess,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def main():
    for script in ('bruce_research_inventory.py','bruce_research_report.py'):
        subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT,check=True)
    inv=json.loads((T/'research_inventory.json').read_text());model_root=T/'landing_worldmodels_v1'
    model_protocol=json.loads((model_root/'protocol.json').read_text())
    if any(digest(Path(p))!=sha for p,sha in model_protocol['frozen_sha256'].items()):raise ValueError('Frozen training inputs changed')
    models={};samplings=[]
    for model,level in [('hierarchy',3),('flat',1)]:
        directory=model_root/model/f'l{level}_seed42';summary=json.loads((directory/'training_summary.json').read_text())
        sample=json.loads((directory.parent/'sampling_audit.json').read_text());samplings.append(sample)
        if summary['device']!='cuda' or summary['epochs']!=3 or summary['pretrained_epochs']!=88:raise ValueError('Unexpected training execution')
        if not all(np.isfinite(v) and v>0 for v in summary['first_gradient_norms'].values()):raise ValueError('Missing gradient')
        models[model]=dict(checkpoint=str(directory/'last.pt'),sha256=digest(directory/'last.pt'),epoch=91,
            parameters=summary['parameters'],train_windows=summary['train_clips'],val_windows=summary['validation_clips'],
            gradient_norms=summary['first_gradient_norms'])
    if [x['exact_clip_sha256'] for x in samplings[0]]!=[x['exact_clip_sha256'] for x in samplings[1]]:raise ValueError('Training windows differ')
    audit=json.loads((model_root/'data_audit.json').read_text());train=audit['splits']['train'];val=audit['splits']['val']
    if set(train['trajectory_hashes'])&set(val['trajectory_hashes']):raise ValueError('Train/val leakage')
    if set(audit['excluded_legacy_test_episode_ids'])&(set(train['episodes'])|set(val['episodes'])):raise ValueError('Legacy test leaked')
    data={}
    for name in ('evaluation_landing_development_2','evaluation_landing_mpc_32','evaluation_landing_choice_ablation_8'):
        path=T/'dataset'/f'{name}.h5';card=json.loads(path.with_suffix('.json').read_text())
        if digest(path)!=card['sha256']:raise ValueError('Dataset hash failed')
        with h5py.File(path) as f:
            data[name]=dict(episodes=len(f['ep_len']),successes=int(f['ep_success'][:].sum()),
                base_force_zero=bool(np.max(abs(f['root_control_force'][:]))==0),
                raw_RGB=all(s['RGB_source'].startswith('causal_rgb.h5') for s in card['episode_sources']),
                sha256=card['sha256'])
    if sum(v['episodes'] for v in data.values())!=42:raise ValueError('Unexpected new runs')
    default=json.loads((T/'late_v4_validation/protocol.json').read_text());unchanged=all(digest(ROOT/path)==sha for path,sha in default['source_sha256'].items())
    if not unchanged:raise ValueError('Previously validated default changed')
    now=datetime.datetime.now().astimezone().isoformat();study=json.loads((T/'landing_mpc_summary.json').read_text())
    result=dict(updated_at=now,models=models,training_episodes=156,validation_episodes=58,matched_training_windows=True,
        legacy_test_not_fitted=True,datasets=data,default_v4_unchanged=True,
        total_source_runs=inv['unique_exported_physical_runs'],total_successes=inv['unique_success_runs'],total_failures=inv['unique_failure_runs'],
        whole_project_complete=False,performance_advantage_established=False,default_promoted=False,
        GPU_process_local_recovered=True,global_driver_repaired=False,hardware=False,PPO=False,
        meaningful_new_unit_tests=4,model_quality_caveat='0.96s right-foot X forecast RMSE approximately4cm on8 executed no-bias branches',
        latency_qualified_for_Khadas=False)
    (T/'landing_delivery_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    p=T/'project_status.json';status=json.loads(p.read_text());status.update(updated_at=now,active_batches=[],
        status='long-state prediction and physical MPC comparison complete for this batch; performance objective remains open',
        latest_delivery=str(T/'本次长时预测与闭环对照_20261205.txt'),latest_model_epoch=91,default_model_epoch=88,
        unique_exported_physical_runs=inv['unique_exported_physical_runs'],unique_success_runs=inv['unique_success_runs'],unique_failure_runs=inv['unique_failure_runs'],
        GPU_process_local_available=True,GPU_currently_available=False,latest_model_default_promoted=False)
    for row in status['requirements']:
        if row['id']=='hierarchy':row['evidence']='Matched H/flat88->91 trained on156train58val; identical3941/1487 event windows,3epochs each. Frozen32: Hlong2/8,Hfine2/8,rule2/8,flatlong1/8; extra hierarchy performance not established.'
        if row['id']=='closed_loop_planner':row['evidence']+=' New experimental full-horizon state-risk MPC uses genuine0.96s forecasts;76H/73flat long calls without short fallback. Not promoted due low success and latency.'
        if row['id']=='delivery':row['evidence']='816 source executions399success417failure including42new9success33failure. Default v4/H88 unchanged, experimental H/flat91 and all data/source/model hashes retained.'
    p.write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    text=f'''本次长时预测与闭环对照（{now}）
本轮完成：恢复任务进程的GPU计算、H/flat实际长时适配、全时域状态风险闭环、32次冻结新种子对照、8次明确的事后消融以及2条开发核对。没有PPO、没有连接真机。所有有界作业已结束。

GPU：NVIDIA官方580.178.04包仅校验/解压于工作目录，私有匹配计算库使RTX3060真实前后向和训练可用；没有升级/修改系统驱动或重启。普通系统环境仍有178/196冲突。新入口scripts/bruce_gpu_exec.py只为指定进程选库，能按重启后实际内核模块版本决定是否使用旧私有库。

模型：H与flat从88轮各追加3轮到91轮，156条训练、58条验证，模型使用同3941/1487个57帧窗口。旧train/val与18/6条箱形校准角色保持隔离，所有测试不拟合。新权重、梯度、GPU日志、训练数据与窗口哈希在landing_worldmodels_v1/。
方法：H用20/40/80ms多速率预测覆盖0.24/0.48/0.96s；粗层训练集观察状态读出经URDF/native FK得到几何与近似接触/DCM风险。直接评价长时物理状态，不使用完整动作成功结果头、不使用未来真值或录制未来指令。分策略候选组内做层间子目标匹配，跨策略比较风险分数；不是上层统一全局子目标的完整梯度规划器。起脚前选择跨越/绕行，动作中每0.24s选择≤2cm/s平滑COM速度修正，不改电机/倾角/接触守卫、不加机身支撑。

冻结新种子32次（8父条件×4方法，两个噪声种子簇，double/skew、4/6cm高、10cm宽偏置障碍）：
  高度规则2/8；H短时MPC2/8；H长时MPC2/8；flat长时MPC1/8。
H长时76次和flat长时73次全部实际使用0.96s，没有短时/无模型退回。所有模型仍选择绕行，没有证明依场景切换策略的收益。H长时相对规则、相对H短时均各赢1输1；没有总体分层优势。
开发两条1成功1失败。额外8次同条件零偏置/仅选择事后消融1/8；与完整H长时8组策略都相同，因此去掉速度修正没有解决问题，不能反过来把额外修正断言为唯一失败原因。
所有成功都需完整足底/机身通过、零碰撞零基座控制力、连续3秒回稳；绕行还需独立1ms完整足底XY路线审计。所有失败均保留。

预测核对：8条零偏置选中绕行轨迹的0.96s右足前/后缘X平均逐轨迹RMSE约4cm，基座X约3.4cm，接触二值准确率约93.75%；足端预测误差量级已接近5cm厚障碍，仍不足以支持可靠落地风险排序。短时抬脚可预测不等于能预判完整回稳。报告landing_choice_only_ablation_v1/prediction_audit.json；属于各自执行轨迹的诊断，不冒充同观测H/flat预测优劣对照。
H长时桌面同步计算中位0.482s，p95约1.119s，超过0.24s规划间隔；视频按仿真时钟播放，不是真机实时资格证明。

本轮新增42源执行9成功33失败，三份H5均evaluation_only；累计816条399成功417失败。新模型/新MPC不提升为默认，原v4和H88源码哈希未变。不能声称整个研究目标完成。

纯仿真复现一个H长时成功案例（输出目录必须新建）：
  cd {ROOT}
  python3 scripts/bruce_gpu_exec.py /home/user/miniconda3/envs/nudt/bin/python scripts/data/bruce/run_landing_mpc_sim.py --arguments output/bruce_hjepa_thesis_20261204/landing_mpc_frozen_v1/double_h04_s30002_hierarchy_long_arguments.json --out output/my_landing_mpc_double4 --method hjepa
该案例10cm宽、Y中心-13.5cm；完整新测试H长时2/8，不把单次成功当普遍效果。
默认跨越/绕行入口仍为scripts/bruce_hjepa_sim.py。当前状态python3 scripts/bruce_research_cli.py status。
证据：landing_mpc_summary.json、landing_mpc_frozen_v1/statistics.json/paired_comparison.json、landing_delivery_verification.json、research_inventory.json、研究证据与复现记录.txt。所有训练/测试/消融角色和原始日志视频保留。
剩余工作应针对粗层物理状态一致性和落地接触事件的可靠预测，并用新的冻结测试验证；不再在30001/2这些测试条件上扫参数。8cm、居中50cm宽梁绕行和真机标定仍未解决，本轮无真机动作。
'''
    (T/'本次长时预测与闭环对照_20261205.txt').write_text(text)
    overview=f'''BRUCE H-JEPA 当前工作总览（{now}）
实际工作目录：{ROOT}
最新成果说明：本次长时预测与闭环对照_20261205.txt；此前07时23续作成果与复现.txt为上一批历史。
新增42次9成功33失败，累计816源执行399成功417失败。全部成功失败视频、RGB、任务/电机/传感器/物理诊断和源码哈希已归档。所有本轮有界作业已结束，无后台训练。无PPO、无硬件连接。
进程私有GPU已恢复：官方178.04包只解压，LD_LIBRARY_PATH计算库匹配当前内核178.04；真实RTX3060梯度和模型GPU训练已验证。系统用户库196.07冲突未全局修复，未重启/改驱动。launcher为scripts/bruce_gpu_exec.py。
新H/flat从88适配3到91轮，train156/val58，3941/1487个57帧事件窗口逐项一致，不拟合任何测试。新MPC真正使用0.96s多速率观察状态预测经URDF/native几何风险评分，非完整动作结果头。32冻结新种子：规则2/8,Hfine2/8,Hlong2/8,flatlong1/8；Hlong76次均用.96没有退回。后验8条零偏置选择消融1/8，开发2条1/2，不混作独立测试。两个噪声簇，不作显著性推论。
新模型仍都选绕行，未证明策略条件切换/分层收益。新8条执行轨迹诊断的.96s右足X误差约4cm、接触准确93.75%；该误差量级不足以可靠排序落地风险。Hlong桌面计算中位约.482秒，非Khadas实时资格。
原默认v4/H88源码和权重未变，新91轮模型/MPC只作研究入口。项目研究性能目标仍未全部建立，不把单次成功、阶段性交付或事后消融当整体毕业验收完成。
核心索引：landing_delivery_verification.json、landing_mpc_summary.json、research_inventory.json、研究证据与复现记录.txt。下一步针对粗层物理状态一致性、接触事件与校准；用新协议新测试，不在已见test扫增益。8cm、宽梁绕行、实机质量/惯量/接触/相机标定仍开放。
'''
    (T/'当前工作总览_20261205.txt').write_text(overview)
    p=ROOT/'BRUCE越障_接续记录.txt';old=p.read_text()
    p.write_text(f'''最新接续（{now}，长时MPC本轮已结束）
已完成所有有界作业，无后台进程。新增42源执行9S33F，累计816源执行399S417F；三新H5为evaluation-only。无PPO、无SSH/硬件。最新说明本次长时预测与闭环对照_20261205.txt、landing_delivery_verification.json。
GPU进程内恢复：NVIDIA官方178.04.run仅校验/解压到runtime，私有计算库匹配内核178.04，RTX3060训练真实成功；系统196.07用户库未改，未重启。scripts/bruce_gpu_exec.py可正确按已加载驱动选择库，勿宣称全局修复。
landing_worldmodels_v1两模型88->91，156train58val，同3941/1487个57帧窗口，所有测试不拟合。H粗层观察状态读出只拟合train，std floor.05，URDF/native几何评价，不用旧失真几何probe。
landing_mpc_frozen_v1 32新测试：height2/8,Hfine2/8,Hlong2/8,flatlong1/8。Hlong76次/flat73次全部.96，没有退回/无模型伪成功。模型均选bypass。Hlong相对height与fine各赢1输1，未证明分层优势。development2条1/2；choice_only8条1/8为事后同条件消融，不能叫独立测试。完整H与choice_only8组策略相同，去偏置不解决问题。
零偏置实际分支.96预测诊断右足前/后缘X平均逐轨迹RMSE~4cm，接触准确93.75%；长时误差仍大，尤其后续摆脚/落地事件。新MPC桌面中位.482s大于.24s间隔，不具实机实时资格。不要把视频编码速度当实时。原v4/H88默认哈希未变，新91只研究，不提升默认。后续应训练粗层物理状态一致性/接触事件，新的测试组验证；不再用30001/2调参或重复换结果头。整体目标仍未完成。

'''+old)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
