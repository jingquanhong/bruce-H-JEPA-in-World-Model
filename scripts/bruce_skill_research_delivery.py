"""Rebuild current factual delivery without resetting historical trial evidence."""
import datetime,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def read(path):return json.loads((T/path).read_text())


def main():
    subprocess.run([sys.executable,str(ROOT/'scripts/bruce_research_inventory.py')],cwd=ROOT,check=True)
    inv=read('research_inventory.json');explore=read('skill_block_shape_exploration_v1/statistics.json')
    canonical=read('canonical_skill_shape_ablation_v1/statistics.json');counter=read('skill_block_shape_counterfactual_v1/statistics.json')
    route=read('route_geometry_fresh_v1/statistics.json');terminal=read('terminal_capture_ablation_v1/statistics.json')
    models=[]
    for directory,label in [('skill_block_forecast_validation_v1','完整窗直接块预测'),('masked_skill_forecast_validation_v1','决策中心截尾掩码'),
        ('canonical_skill_forecast_validation_v1','控制等价参数规范化'),('proprio_skill_forecast_validation_v1','去视觉的运动预测头'),
        ('current_controller_skill_forecast_validation_v1','同控制器18训练轨迹、40遍'),
        ('current_controller_steps_forecast_validation_v1','同控制器18训练轨迹、匹配1960次更新'),
        ('profile_skill_forecast_validation_v1','显式已知控制配置、全156训练轨迹')]:
        path=T/directory/'report.json'
        if not path.exists():continue
        r=json.loads(path.read_text());values=[]
        for name in ('hierarchy','flat'):
            m=r['metrics'][name+'/0.96'];values.append(f"{name}足端RMSE={m['max_foot_RMSE_m']*100:.3f}cm、接触准确率={m['contact_accuracy']*100:.2f}%、原门槛通过={r['gate'][name]}")
        models.append(label+'：'+'；'.join(values)+'。')
    coverage=read('current_controller_coverage_v1/statistics.json') if (T/'current_controller_coverage_v1/statistics.json').exists() else None
    expanded=read('coverage_skill_forecast_validation_v1/report.json') if (T/'coverage_skill_forecast_validation_v1/report.json').exists() else None
    now=datetime.datetime.now().astimezone().isoformat()
    text=f'''BRUCE/H-JEPA 数据与仿真后续成果，更新时间 {now}
范围：只进行本地仿真、数据和世界模型研究；不训练PPO，不连接、控制、部署或标定真机。
整体研究性能目标尚未完成。所有旧失败、旧精度门槛和原协议均保留；不把一个成功视频代替总体结果。

1. 新形状探索及真实分支诊断
新增低拱形low_arch、相向楔形opposed_wedges，物理宽50cm居中/10cm偏置13.5cm，前后厚5cm、高4cm。训练数据仍为箱形。权重冻结后指定新分解几何与seed42001/2，每个方法8次共24次；这是明确声明的精度未合格模型探索，不是资格测试。
高度规则1/8、flat2/8、H3/8。H对高度规则赢2输0平6，对flat赢1输0平7；只有2噪声簇，未建立总体分层优势。H低拱窄场景两次合格绕行；宽场景只有cross可行，三种方法全轨迹相同，不能声称模型提高了宽障碍控制成功率。
两条楔形窄障碍H误选cross失败；同条件事后强制bypass两次成功。前1450个500Hz状态/命令及146帧RGB完全相同；这是分支因果诊断，不能当成新独立泛化样本。绕行通过1ms整脚底水平路径复核，跨到障碍上方不能算绕行。
规范化near/depth、保持far和实际深度图不变的8次事后控制消融：H1/4、flat1/4；H比原方案少1次成功，不能推广为修复。

2. 数据与模型诊断
自回归误差诊断中，未来真观测只用于明确标注的teacher-forcing离线诊断，从未作为在线规划输入。
旧完整2s训练窗口使当前控制器11条训练失败中的7条在实际2.9s决策时刻被排除；已改为每回合20个决策中心上下文，包含精确决策时刻。只训练真实存在的未来帧，截尾后的占位张量显式零损失，不编码、不补录终端姿态。原156训练58验证，3120/1160上下文，模型和源数据哈希保留。
GPU使用工作目录中的匹配计算库，只影响本任务进程；未换系统内核或全局驱动。父编码器停在114轮，各新预测头独立初始化并保存固定末轮；不把附加预测头轮数写成原JEPA继续训练轮数。
'''+'\n'.join(models)+'''
原足端2cm/接触90%精度规则不变，验证使用之前已研究的6条箱形分支/1噪声簇，不称独立新测试。2s仅4条未截尾分支有真目标，失败后无数据时不补帧。
发现15维宏动作遗漏已知控制配置：190条历史回合为polynomial末端、无motion-aware IMU，24条当前控制器为exponential、有12mm捕获裕量等。该差异可导致条件混叠，但尚不能说是唯一失败原因。同控制器分层拟合只按已知配置选18train/6val，不按成功标签选样本；父编码器仍使用原训练集。40遍小样本只有240次更新，另固定相同1960次优化预算对照，全部版本保留。最后显式输入11维已知控制配置，恢复使用全部156train/58val，只拟合物理状态、足端和接触；无成功标签、形状ID或物理引擎真值输入。
数值输入严格审计的flat视觉坐标绝对差0.00219未过1e-4，此失败保留；物理输出敏感性独立检查最大足端差0.091mm、物理身份坐标/已知动作差为零。后者不是放宽运动预测质量门槛。

3. 强几何基线与末端回稳
''' + f'''四个新噪声种子43001..4，已看过的两种窄形状共8次，深度几何自动选择可行绕行：{route['successes']}/{route['trials']}成功；低拱{route['families']['low_arch']['successes']}/4，楔形{route['families']['opposed_wedges']['successes']}/4。这是不用学习模型的强基线，不计为H-JEPA收益。3次失败保留：绕过后回稳不足，不能把双脚到了远侧就标成功。
落地诊断显示43002分支回稳时所请求的近似压力中心逐渐跑到脚跟后，提示固定捕获参考与实际接触不匹配；该CoP是观测状态/LIP推算，非物理引擎测得的真实CoP。
既有DCMStandingReference替换exponential的4次事后单因素消融：{terminal['successes']}/4，对照原末端2/4；赢{terminal['paired_wins']}输{terminal['paired_losses']}。前4秒状态/命令完全一致，不扫增益、不放宽守卫。该变体没有改善，拒绝替换默认。

4. 数据、证据、复现
累计去重导出{inv['unique_exported_physical_runs']}个源执行目录，成功{inv['unique_success_runs']}、失败{inv['unique_failure_runs']}；配对分支和重复执行不是同数量的独立物理条件。
本阶段5个新评价数据集：24探索(6S18F)、2反事实(2S0F)、8参数规范化(2S6F)、8新噪声几何基线(5S3F)、4末端控制(1S3F)。均evaluation_only_do_not_train，含原始RGB/深度/命令/状态/标签/视频及源码协议哈希。
全部执行根控制力为零，原电机/接触/倾角保护未变；成功要求两整脚底和机身完全越过、无障碍碰撞，并连续3s站稳。没有给机器人加支撑出视频。
当前相关18项单元测试通过：历史/未来时序、截尾零梯度、等价动作、运动头视觉不变性和脚底/全身凸包几何。历史其他阶段检查见原记录。
配对仿真视频：{T/'skill_block_shape_exploration_v1/media/low_arch_narrow_paired_comparison.mp4'}
该视频只展示一个H绕行成功例及同条件两失败，完整24次统计在同目录statistics.json。
原始清单：research_inventory.json，视频索引evaluation_video_index.json。
复现审计：nudt/bin/python scripts/bruce_skill_followup_report.py；nudt/bin/python scripts/bruce_route_terminal_report.py；nudt/bin/python scripts/bruce_research_inventory.py。
新训练入口通过scripts/bruce_gpu_exec.py启动，对应所有bruce_*skill*training.py及其protocol/status/metrics文件。已存在输出目录禁止覆盖，不应重复启动；确需重跑先改为新输出目录并声明实验角色。

5. 当前仍缺的工作（不包含PPO及真机）
多种未见形状上的可靠自主选路和完整跨越/绕行；稳定的长时物理与接触预测；末端回稳；用强基线和真正冻结新条件建立模型的增量价值。
已有高层单次起脚前选择及低层WBC反馈，不把它冒充每步高层MPC。旧连续MPC负面试验仍保留，尚不满足稳定多策略连续重规划目标。50cm宽居中障碍的侧向绕行仍未实现。
默认v4/H88未修改，所有本轮候选都没有推广。当前进展不等于整个硕士项目已完成。
'''
    if coverage is not None:
        extra=f'\n6. 当前控制器覆盖补采（后续阶段）\n36条箱形专家分支16成功20失败：4cm9/12、5cm7/12、6cm0/12；宽居中cross和窄偏置cross/bypass，4新种子44001..4。这是按预定分支采集的拟合数据，不是H-JEPA自主选路评价，也不是新形状测试。全部根力0、12对窄分支前缀一致、成功绕行均经水平整脚底路径检查。\n与原24箱形当前控制器分支合并为60条current_controller_box_60.h5：25成功35失败、20546帧。按父组及种子固定分成45train(20S25F)/15val(5S10F)，其中新增27train/9val；所有新形状评价保持隔离。数据去重后的总数已在前文更新，60包含已存在的24来源，不能把60全算新增。\n'
        if expanded is not None:
            extra+='H/flat父编码器114冻结，物理预测头显式11维已知控制配置、45/15同数据，40重采样阶段各1960次更新；1个模型种子42，无PPO、无成功结果头。\n'
            for group in ('previous6validation','fresh9validation'):
                values=expanded[group]
                extra+=group+'：'+'；'.join(f"{name}足端RMSE={values[name]['max_foot_RMSE_m']*100:.3f}cm，接触={values[name]['contact_accuracy']*100:.2f}%" for name in ('hierarchy','flat'))+'。\n'
            extra+='总15条首0.96s：H2.459cm/98.33%，flat3.556cm/91.67%，原2cm门槛均失败。2s仅10条完整目标，不能用其误差替代首0.96s的15条门槛。新9条说明H这套多速率预测的物理误差小于flat这套，但不是选路成功率提升证据；物理头屏蔽视觉历史，不可把它直接归因于视觉JEPA分层表示。仍需匹配参数量和多模型种子的进一步归因。\n模型缓存900train/300val上下文，没有终端补帧；已知配置来自命令侧，形状ID、成功标签、隐藏质量和物理真值不进入模型预测输入。新36原始结果、全部源哈希/前缀、模型及新9验证预测均保留。\n'
        extra+='当前无未完成后台采集或训练（以project_status.json及实际进程为准），不声称后台会无限继续。剩余重点是末端接触/回稳及可靠动作预测与强基线的真实规划收益。\n'
        text+=extra
    delivery=T/'数据修正与新形状后续验证_20261205.txt';delivery.write_text(text)
    state=read('project_status.json');active=[]
    if (T/'current_controller_coverage_v1/protocol.json').exists() and not (T/'current_controller_coverage_v1/summary.json').exists():active.append('current_controller_coverage_v1')
    for suite in ['profile_skill_worldmodels_v1','coverage_skill_worldmodels_v1']:
        f=T/suite/'status.json'
        if f.exists() and json.loads(f.read_text()).get('stage')!='training_complete':active.append(suite)
    if (T/'coverage_skill_forecast_validation_v1/report.json').exists():
        state['expanded_coverage_forecast_evaluation']=str(T/'coverage_skill_forecast_validation_v1/report.json')
    state.update(updated_at=now,status='Simulation followup artifacts audited; research performance goals remain open',
        active_batches=active,latest_delivery=str(delivery),latest_worldmodel_training=str(T/('coverage_skill_worldmodels_v1' if expanded else 'profile_skill_worldmodels_v1')),
        latest_forecast_evaluation=str(T/('coverage_skill_forecast_validation_v1/report.json' if expanded else 'profile_skill_forecast_validation_v1/report.json')),
        latest_physics_evaluation=str(T/'route_geometry_fresh_v1/statistics.json'),
        latest_research_evaluation=str(T/'skill_block_shape_exploration_v1/statistics.json'),
        unique_exported_physical_runs=inv['unique_exported_physical_runs'],unique_success_runs=inv['unique_success_runs'],unique_failure_runs=inv['unique_failure_runs'],
        whole_project_complete=False,overall_success_claim=False,research_performance_goal_established=False,
        current_work='All completed studies preserved; controller-stratum forecast diagnostic' if active else 'Completed bounded followup; unresolved simulation reliability and model benefits listed in delivery')
    for item in state['requirements']:
        if item['id']=='delivery':item['evidence']=f"{inv['unique_exported_physical_runs']}source executions,{inv['unique_success_runs']}successes,{inv['unique_failure_runs']}failures; latest audited delivery: {delivery}"
        if item['id']=='perception':item['evidence']='Depth-only metric height map and causalURDF selfmask; observed Yedges used for bypass. Hardware excluded from current task.'
    (T/'project_status.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    overview=T/'当前工作总览_20261205.txt';old=overview.read_text();marker='以下为此前阶段的历史总览（以顶部更新为准）\n'
    historical=old.split(marker,1)[1] if marker in old else old
    overview.write_text(text+'\n'+marker+historical)
    handoff=ROOT/'BRUCE越障_接续记录.txt';old=handoff.read_text()
    summary=f"最新接续 {now}：已归档{inv['unique_exported_physical_runs']}源{inv['unique_success_runs']}S{inv['unique_failure_runs']}F。24探索H3/8flat2/8height1/8；2强制楔形绕行均S；canonical8 H1/4flat1/4；新4种子几何规则8次5S3F；末端dcm4次1S3F比原2/4差，不采用。18当前相关测试通过。当前作业{active}。当前控制器新36已完成16S20F、合并60箱形专家为45train15val；新coverage模型H/flat固定1960更新，15val H2.459cmflat3.556cm未过2cm，模型验证详见coverage_skill_forecast_validation_v1/report.json；勿重复启动。全成果见{delivery}。当前只仿真/数据/世界模型，无PPO无硬件。整体研究可靠性、长时预测和分层收益仍未完成；不以硬件标定为本任务欠项。旧结果全部保留。\n\n"
    handoff.write_text(summary+old)
    subprocess.run([sys.executable,str(ROOT/'scripts/bruce_research_report.py')],cwd=ROOT,check=True)
    print(str(delivery))


if __name__=='__main__':main()
