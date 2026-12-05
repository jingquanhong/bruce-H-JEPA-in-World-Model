"""Generate a Chinese evidence/reproduction note with explicit open requirements."""
from pathlib import Path
import json,datetime
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    inventory=json.loads((T/'research_inventory.json').read_text());stamp=datetime.datetime.now().astimezone().isoformat()
    datasets='\n'.join(f"  {Path(d['path']).name}: {d['episodes']}条，{d['successes']}成功/{d['failures']}失败，{d['frames']}帧；{d['partition']}" for d in inventory['datasets'])
    studies=[]
    for s in inventory['studies']:
        rates='，'.join(f"{m} {r['successes']}/{r['trials']}" for m,r in s['methods'].items())
        studies.append(f"  {s['name']}: {rates}")
    fresh_path=T/'fresh_shape_frozen_expanded/statistics.json'
    fresh='冻结新形状主试验尚未形成完整统计，见CLI实时进度。'
    if fresh_path.exists():
        r=json.loads(fresh_path.read_text())
        rates='，'.join(f"{m} {v['successes']}/{v['trials']}" for m,v in r['methods'].items())
        fresh=f"冻结的新形状主试验已完成{r['episode_count']}次：{rates}。同条件前缀一致检查={r['prefix_all_passed']}；基座外力全部为零={r['all_base_forces_zero']}。完整统计及种子簇分析见fresh_shape_frozen_expanded/statistics.json。选项一致性={json.dumps(r.get('option_comparisons',{}),ensure_ascii=False)}。"
    text=f'''BRUCE + H-JEPA 研究证据与复现记录（持续更新）
更新时间：{stamp}
项目总状态：进行中，尚未全部完成。未完成项列在第九部分。
本记录描述已经生成的代码、数据和实验，不代替毕业论文、导师验收或真机部署资格证明。

一、研究范围和复用来源
用户目标是在无臂 BRUCE 上完成不同形状障碍的仿真越障，以成功和失败轨迹适配 H-JEPA，并完成前瞻规划、分层对照、想象提议、计算优化与评价。当前不训练 PPO、不连接 Khadas、不使能真实电机。
实际任务书为“基于 H-JEPA 分层世界模型的双足机器人多策略避障研究”，正文见 requirements/任务书正文_不重复.txt。任务书以绕行和单足跨越为基本策略，跳跃为扩展，最终性能验证在仿真完成。用户又提出硕士研究标准；学校、导师的具体验收口径尚未提供。
H-JEPA 网络、分层嵌入和宏动作编码复用本仓库 h_jepa，原许可见仓库 LICENSE。BRUCE 的原生运动学、动力学和 WBC 数学复用 BRUCE-OP 源码，原许可见 BRUCE-OP-main/LICENSE。新增内容包括严格观测边界、执行器仿真、形状/深度地图、任务动作数据接口、预测反馈候选、结果评分器、提议器蒸馏、配对协议及统计审计。应在论文中分别说明复用、适配和新增实现，并如实记录辅助开发过程。
参考项目：https://github.com/kevinghst/H-JEPA；https://wiki.bruce-op.com/index.php/Main_Page。
想象提议借鉴了世界模型内优化/再验证的思路；本实现没有复现 World-Gymnast 或 World4RL 的 RL/VLA 训练流程。

二、物理模型和真实数据依据
模型为无臂、自由基座、十个腿部执行器的 BRUCE。参考障碍尺寸沿 Y 为50cm、沿 X 为5cm、沿 Z 为4cm；不能交换前后厚度和高度。底层为500Hz任务/WBC控制，物理步长0.5ms，观测与录像50Hz。只有十个关节获得力矩，执行中不写基座位姿，不对基座施加支撑力；每条记录保留基座外力审计。
电机使用原有耦合坐标、角度/速度/扭矩-电压限制和噪声/延迟模型。10rad/s与原有角度、电流/扭矩剂量、15度估计倾斜等检查保持生效。质量名义值4.2649kg，主实验质量倍数1.06，电压16.27V。整机未称重，接触、惯量和闭环响应仍有未识别误差。
hardware_calibration.json只读分析了10次归档真机基础记录；电压、关节坐标、初始化与主机交换时间可作为模型依据。主机通信往返不是电机时间常数，降采样 IMU 差分不是500Hz白噪声标定。MuJoCo主实验接触时间常数10ms，属于未实机标定的接触假设，5ms/20ms结果不同，不能因此宣称可直接部署真机。
接触观测是仿真的二值测量，控制器不读取连续地面接触力。当前 RGB-D 来自外置静态仿真相机，不能冒充 Orbbec 实机外参已标定。

三、数据、时间与坐标约定
原始32维观测为关节q10、dq10、机身四元数wxyz4、世界系陀螺3、世界系速度3、双脚接触2。增加因果滚动接触里程计位置3后，模型观测为35维。RGB224x224降至64x64。原始电机请求300维=20ms内10个2ms时刻的力矩/位置/速度各10；模型使用130维任务动作=10x(接触相位1、COM位置3、COM速度3、右踝位置3、左踝位置3)。电机请求是诊断数据，主方案通过估计状态反馈重新计算电机控制。
qpos/next_qpos、真实足底包围盒和物理诊断仅用于标签、探针和评价；不拼入因果观测，也不把录制的未来控制指令塞给在线预测器。模型候选由当前历史和独立克隆的任务状态机生成，假想未来反馈来自预测状态。
数据清单：
{datasets}
按源运行目录去重，目前已导出{inventory['unique_exported_physical_runs']}条物理轨迹，其中{inventory['unique_success_runs']}成功、{inventory['unique_failure_runs']}失败。重复收录在36条和168条文件中的源轨迹只计一次。配对分支共享动作选择前的状态，不能将分支或相邻帧当成独立样本。
135条完整交叉测试已单独导出为 factorial_shape_test_135.h5（91成功、44失败），文件显式标为 evaluation_only_do_not_train。模型训练与结果评分不使用这些形状测试结果。训练/验证按完整初始条件组隔离，见 research_inventory.json 的 split_audit。早期6条尺寸测试已被查看，不能称为未触碰的最终测试。
软件异常、被中断记录不作为物理失败样本；跨越与绕行数据须显式区分。导出器会拒绝有基座支撑、伪成功、对齐不全、非有限数据或未经显式允许的其他策略。

四、预测、候选和执行方法
低层专家为有限时域LIP/COM-落脚点规划、DCM落脚修正和 BRUCE WBC，不是 PPO。H-JEPA 学习短时/粗粒度预测，结果评分器另用真实模拟执行的成功/失败监督；不能把有监督结果评分器的作用全部归因于自监督 JEPA。
三个层级的时间步长为20/40/80ms。短时模型的训练预测范围分别为0.24/0.12/0.24s；早期代码将L2外推到了0.24s，新流式版本只保留受训练的范围。长时模型为L1 0.24s、L2 0.48s、L3 0.96s，并用仅训练集拟合的粗层35维观测读出进行反馈；单层长时对照训练至0.96s。数值一致性检查见 hierarchical_feedback_checks.json。
主动作库四项为：额外净空2cm；额外净空1mm；额外净空4cm；额外净空2cm并加COM速度偏置(+0.02,-0.02)m/s。选项均有配对真实物理执行标签。离地前选择一个完整选项，两脚完成前保持该选项；执行期间WBC持续闭环，模型继续监测。主成功结果不应描述为每80ms任意改一次动作的连续MPC；早期连续偏置重规划有失败记录。
候选成本使用模型预测足端几何、深度高度图碰撞、角度/速度风险、任务进展和结果评分；上层选子目标、下层在相同候选库中匹配。可选接触/摩擦/逆动力学筛查实现于 predictive_dynamics_screen.py，但未证明带来成功率提升，主成功协议未启用它。
成功要求完整双脚足底后缘越过障碍远侧5mm、机身越过远侧3cm，无碰撞且无基座支撑，并连续稳定保持3秒。停止、只抬脚、仅脚尖越过或最后被托住均不计成功。

五、已经完成的对照与消融
{chr(10).join(studies)}
最新完整交叉协议为3种未参加拟合的形状（偏顶屋脊、三横梁、倒角棱柱）x 3种高度x 5个新扰动种子，共45条件、135次执行。分层34/45、单层27/45、规则30/45；4cm组分别为12/15、10/15、6/15。
不同形状此前已有其他种子的开发结果，因此这里是新种子检验，不应说第一次看到这些形状族。所有45条件共用5个扰动种子簇；按种子簇分析，分层优于单层/规则的置信区间仍覆盖零或边界，不能宣称已证明显著优势。图见 figures/factorial_shape_success.png。
单因素敏感性在一个新种子上比较质量、摩擦、电压、响应、延迟与噪声：规则9/11，分层和单层均1/11。它暴露了学习选择器的不稳定，不能只引用成功案例。图见 figures/parameter_sensitivity.png。新增矩形专家样本正在用于检查训练覆盖不足的假设，不会把这些测试轨迹回流为训练标签。
早期9条件消融为完整8/9、去分层7/9、去结果评分3/9；结果评分器贡献很大，单独分层的作用证据弱。长时预测分层6/9、单层1/9，但短时分层为8/9，不能声称延长时域必然改善控制。长短模型的预训练/适配历程也不完全相同，不能当作纯粹单因素时域消融。

六、想象提议与计算优化
世界模型只在训练历史上评估候选，蒸馏得到小型提议网络，再用世界模型与风险成本验证其短名单。旧验证组教师首选一致率1.0只覆盖3个初始条件；它是教师排序的一致性，不是物理安全概率。物理验证提议版8/9，与完整搜索总成功数相同，但有一个条件选项不同，不能说所有轨迹相同。
平稳双支撑阶段将模型监测间隔从80ms增至160ms，500Hz真实底层控制不变。旧9条件中，监测调用463次降至354次（减少23.5%），全部9组物理状态、电机请求、力矩和任务轨迹逐项一致。见 runtime_audit.json。历史两批墙钟时间有并行负载差异，不能直接据此声称整体更快。
流式推演去除了重复细层预测和无训练依据的短时L2外推。planner_benchmark.json记录同一输入/模型/选项的交错微基准，公共受训时域内指令相同、潜变量差约1e-6；加速还包含减少未受训输出的贡献。所有计时属于桌面同步仿真，规划期间物理时间暂停，不构成Khadas实时资格。

七、自己复现一次仿真
先进入仓库：
  cd {ROOT}
查看实时文件状态：
  python3 scripts/bruce_research_cli.py status
新跑一次4cm高、前后5cm、横向50cm的倒角障碍：
  python3 scripts/bruce_research_cli.py run --controller hjepa --family chamfered --height 0.04 --depth 0.05 --width 0.5 --seed 16002 --out output/bruce_hjepa_thesis_20261204/my_new_trial
入口会自动调用本机nudt环境，只运行MuJoCo。输出目录必须是新的，不覆盖已有证据。--controller fixed/flat/hjepa使用同一底层；fixed的--option reference/low/high/bias可逐个验证固定专家选项。--noise、--mass-scale、--voltage可改变声明条件。--dry-run只显示命令/几何。
此入口已实际执行一次seed16001的4cm试验并成功保持3秒，记录位于 cli_example_validation。其他参数仍可能失败，按result.json计数。
查看已保存的成功视频路径：
  python3 scripts/bruce_research_cli.py example
重建统计：
  /home/user/miniconda3/envs/nudt/bin/python scripts/bruce_thesis_report.py output/bruce_hjepa_thesis_20261204/factorial_shape_robustness
完整协议在*_protocol.json；需要新的输出目录才能重跑。源码、模型、探针、预处理审计和每次执行的源哈希均保留。

八、对失败的解释与下一步依据
敏感性失败提示旧评分器仅两个训练噪声种子可能导致选项偏置；这仍是待验证的解释。当前扩展数据为30个训练初始条件组/10个训练种子、12个验证组/4个验证种子，均为矩形障碍，先完成同数据分层/单层适配再用新种子评价。
绕行失败已涉及预览支撑点与低层实际支撑线差异、接触反复跳变、第一脚落地被误当作第二脚已能离地，以及停止时尚未加载的摆动脚失去位置任务。新方案保留真实双支撑，独立检查下一次离地条件，并尝试落脚恢复。扩大的绕行工作区须在配置中明确，不等于放宽电机或机身倾斜限制。当前未获得可复核的完整自主绕行成功。

九、尚未达到的总目标
1. 无外力支撑的自主绕行和策略切换尚未成功；因此“完整多策略”不能验收。
2. 新增数据适配、独立测试、提议器复核尚在进行；不提前填入结果。
3. 尚未证明H-JEPA具有显著的总体优势，也未证明可应对任意未见障碍。
4. 真实质量/惯量、接触与响应、相机外参仍有未标定参数；本轮不进行实机部署。
5. 学校论文、开题、翻译、答辩材料与导师验收口径仍需按实际要求整理；当前提供研究证据和复现资料，不伪称已满足学位授予条件。
'''
    text=text.replace('最新完整交叉协议为3种未参加拟合的形状','上一轮完整交叉协议为3种未参加拟合的形状')
    text=text.replace('新增矩形专家样本正在用于检查训练覆盖不足的假设','新增矩形专家样本已完成同数据分层/单层适配，用于检查训练覆盖不足的假设')
    text=text.replace('先完成同数据分层/单层适配再用新种子评价','同数据分层/单层适配均已完成20轮，随后冻结模型进行新形状评价')
    text=text.replace('2. 新增数据适配、独立测试、提议器复核尚在进行；不提前填入结果。','2. 新增数据适配已完成；冻结形状评价与提议器复核的完整情况见后附补充记录。')
    text+='\n十、扩展模型与首次遇见形状的冻结评价\n'
    text+='扩展三级和单层模型均使用168条矩形物理轨迹，从65轮追加20轮，总计85轮。没有PPO，也没有把形状测试结果回流拟合。\n'
    text+='测试前冻结三种此前未执行的形状：split_bar分段横梁、staggered_bar错位横梁、pyramid_beam金字塔形梁。三高度x五新种子x五方法共225次。原373项源码/模型哈希在恢复后均匹配；遗漏依赖的打包修复有独立记录，没有改变原冻结控制和模型。\n'
    text+=fresh+'\n'
    text+='实际传感转换触及既有坐标工作域的异常，用原始传感包、原始日志及哈希另建evaluation_label.json，保留为失败；不修改原result.json，不移除守卫，不重新执行这些失败。仅对对齐HDF5截取完整20ms块，不补造终端数据。导入错误和被中断记录仍不计物理失败。\n'
    proposal_path=T/'models/expanded_option_proposal/report.json'
    if proposal_path.exists():
        p=json.loads(proposal_path.read_text());text+=f"扩展提议器使用30个训练组、12个验证组的想象排序，验证首选一致率{p['top1_teacher_agreement']:.3f}；是教师排序一致性，不是物理成功率。额外30次4cm对照属于预先固定全部条件的补充消融，不冒称新的未触碰形状测试。\n"
    text+='已归档基础电流响应识别支持约2ms主机命令滞后/0.25ms电流时间常数，主物理协议仍保留假设2ms响应和2ms延迟；该识别未证明单足支撑机械响应。见hardware_calibration.json。\n'
    bypass_path=T/'typed_early_bypass_smoke/result.json'
    if bypass_path.exists():
        bypass=json.loads(bypass_path.read_text())
        if bypass.get('success') and bypass.get('strategy',{}).get('qualified_bypass'):
            text=text.replace('当前未获得可复核的完整自主绕行成功。','已获得可复核的窄障碍自主绕行；范围和后续联合评价见第十二部分。')
            text=text.replace('1. 无外力支撑的自主绕行和策略切换尚未成功；因此“完整多策略”不能验收。','1. 窄障碍自主绕行已有合格样本；联合模型选择的完整结果与适用范围仍须按第十二部分核对，不扩大为宽障碍或任意形状能力。')
    text+='\n十一、运行环境核验\n'
    text+='2026年12月5日实际在RTX3060上完成三级H-JEPA训练模式前向和反向，三级均有有限非零梯度，未更新模型。当前BRUCE适配版约151万参数、64x64图像、PyTorch2.7.1+cu128；不等同于复现原论文全部大型配置。此前笼统说电脑内核不能运行H-JEPA不准确；具体原始报错尚未核实，不编造修复原因。证据为local_hjepa_runtime_verification_20261205.json。\n'
    text+='\n十二、显式跨越／绕行数据与执行衔接\n'
    text+='新增绕行方案通过观测侧边界避让；足底整体越过观测远面后解除侧向捕获限制，并在双支撑中恢复尚未实际承重的脚的位置任务、恢复计划COM高度。只改任务和十个电机指令，不施加基座支撑。独立1ms足底XY审计和全身实际碰撞检查共同约束成功；脚从障碍上方经过不计绕行。\n'
    text+='typed_early_bypass_smoke在4cm高、10cm宽、5cm厚、Y中心-13.5cm的障碍旁完成绕行并稳定3秒。它与multistrategy_experts_v1/00_bypass的完整状态、任务、电机指令和施加力矩逐项一致；见typed_strategy_execution_equivalence.json。该范围不包括居中50cm横梁绕行。\n'
    text+='配对专家共38条（10成功28失败），训练9组、验证2组、测试8组，每组跨越／绕行各一条。训练仅box，测试round/triangular；按扰动种子分别3/1/2个隔离。所有19组在2秒决策前的物理/控制前缀逐项一致，详见typed_strategy_prefix_audit.json。6/8cm候选仍有膝部碰撞或执行器超限，不能声称这些高度可绕行。\n'
    text+='与已有168条合并为206条，其中79成功127失败；138条训练、52条验证、16条新形状测试。新形状测试只用于评价，不用于JEPA拟合或结果读出拟合。两模型只追加3轮以控制计算预算，保留旧模型、优化器续训记录和同数据对照。\n'
    text+='策略选择放在重心转移开始之前，避免将跨越的前缀接到绕行中段。两个候选分别由相同历史克隆任务状态机，再用预测反馈推演0.24秒。完整选项成功／失败读出是单独监督，不声称世界模型已经精确预演完整7秒动作。另有显式小幅抬脚高度代价作为动作努力代理；它不是实测能耗，贡献必须通过消融核对。\n'
    text+='新读出验证组没有成功样本，因此固定正则化、不用其挑成功阈值；概率未获可靠校准。不能把单次执行成功当作高成功率或分层优势。\n'
    joint=T/'typed_multistrategy_frozen_v1/statistics.json'
    if joint.exists():
        r=json.loads(joint.read_text());text+='联合冻结试验：'+'，'.join(f"{k} {v['successes']}/{v['physical_trials']}" for k,v in r['methods'].items())+'。\n'
        text+=f"模型选择之前缀一致={r['prefix_all_passed']}；基座控制外力全零={r['all_base_forces_zero']}；冻结哈希一致={r['frozen_integrity_match']}。仅两个扰动种子簇，不能宣称显著优势。完整选项选择、退回原参考与成功率分开见typed_multistrategy_frozen_v1/statistics.json。\n"
    else:text+='联合独立物理验证尚在后台流水线中；不提前写入成功率。状态文件为multistrategy_evaluation_status.json。\n'
    effort=T/'typed_effort_only_ablation/summary.json'
    if effort.exists():
        r=json.loads(effort.read_text())
        text+=f"补充无世界模型、无结果头的努力代价规则复核：{r['successes']}/{r['trials']}成功，其中{r['identical_hjepa_trajectories']}条与H-JEPA的整条物理/电机轨迹逐项一致。这是已见同条件的事后消融，不冒充新的未触碰测试；轨迹一致的条件不能证明世界模型的额外作用。\n"
    text+=f'''单独复现已验证的绕行（纯仿真，新输出目录）：
  cd {ROOT}
  /home/user/miniconda3/envs/nudt/bin/python scripts/data/bruce/run_native_detour_sim.py --arguments output/bruce_hjepa_thesis_20261204/multistrategy_experts_v1/00_bypass_arguments.json --out output/bruce_hjepa_thesis_20261204/my_bypass_replay --task-mode diagonal
这个参数文件对应4cm高10cm宽、5cm厚、Y中心-13.5cm的场景。所有结果仍属仿真，不是实机操作指令。
'''
    latest=T/'late_profile_summary.json'
    if latest.exists():
        r=json.loads(latest.read_text());text+='\n十三、当前可复现的晚决策与运动感知配置\n'
        text+='新入口scripts/bruce_hjepa_sim.py自动生成几何、读取带噪深度、筛除当前无法绕过的宽障碍方案，临抬脚由模型评分。窄场景两个选项共享COM转移前缀，宽场景保留原生跨越前缀。默认不加载早期完整选项结果头，避免将2秒决策时刻的监督头误用于2.9秒。\n'
        text+='按时间顺序保存33条新阶段记录（17成功16失败），包含失败的下蹲、足压、缩短步时和垂直保持实验。它们未用于新增模型训练，按evaluation_only导出；开发记录与最终核对明确区分。\n'
        text+='最后固定配置：运动感知覆盖准备阶段；12mm外侧捕获裕量；指数水平刹停、measured_stop垂直衔接；未启用实验下蹲或足部下压。原来的静态重力更新会把准备阶段的运动加速度带入姿态；两条匹配失败开启运动感知后成功，移动速度估计p95误差约减半。不能把这两个已用于开发的条件当作独立最终测试。\n'
        text+=f"最后6次核对{r['final_profile_successes']}/6成功，含3个新种子几何条件和3个回归条件，只有3个共享扰动种子。模型仍是固定88轮检查点，代码哈希一致。六次预测均包含摆腿，峰值电机速度约7.31rad/s，基座外力全零，未测得接触的优化点无超过1N的虚假支撑请求，均连续站稳3秒。见late_v4_validation/forecast_and_physics_audit.json。\n"
        text+='在一个共享前缀的双分支诊断中，模型预测高/低抬脚高度差18mm、实际约22mm；移动脚高度RMSE约2.5/0.7mm，恒速约20/12mm；其他维度并非都优于恒速，完整结果见late_counterfactual_forecast_audit.json。这是训练初始条件下的诊断，不是独立泛化统计。\n'
        text+='新33条数据已通过真实三级H-JEPA loader及CUDA前向检查，没有更新模型、没有回流训练。当前基本运行和归档已经可复现，但分层额外收益、任意未知障碍成功和实机资格仍未建立；旧负面评价不被新演示替代。操作命令、最新视频和限制见本轮成果与运行说明_20261205.txt。\n'
    bank=T/'late_counterfactual_bank_v1/statistics.json'
    if bank.exists():
        r=json.loads(bank.read_text());text+='\n十四、07:23接续的同前缀反事实预测核对\n'
        text+='固定v4底层、两个新噪声种子、round/triangular两种既有形状和4/6cm两高度，共8父条件、16条实际分支。动作前RGB、本体、历史动作和物理控制前缀全部逐项一致；四个既有模型先预测两种方案，再执行指定分支，不输入录制未来指令或未来真值。\n'
        text+='物理结果：'+'，'.join(f"{k} {v['successes']}/{v['trials']}" for k,v in r['physical'].items())+'；8组中5组两个策略结果不同。6cm绕行有2/4成功，但仍只限10cm宽偏置障碍，不能扩大为居中50cm横梁绕行。\n'
        text+='0.24秒确定性URDF读出：分层模型摆动脚底Z误差约1.23mm、单层约3.08mm；单层在足端X和基座X方面更好，不能以单一指标宣称整体优势。旧0.96秒诊断线性探针对单层外推到不可能的倾角，属于读出问题，不可把其大误差冒充模型分层优势。\n'
        text+='保留原错误数值，另用现有训练集观测状态读出+URDF做事后诊断，未拟合任何测试数据。修正读出后长单层足端误差优于长分层；见late_counterfactual_bank_v1/readout_diagnosis/report.json。长短模型训练谱系不同，不能把变化全归因于时间范围。\n'
        text+='16条导出evaluation_late_counterfactual_16.h5，仅评价，不回流训练。没有无效预测或缺失0.96秒目标；并不意味着所有有限预测都具有物理保证。配对库是专家/预测诊断，不是新规划器的在线成功率。\n'
    readout=T/'late_outcome_frozen_v1/comparison_with_interaction.json'
    if readout.exists():
        r=json.loads(readout.read_text());text+='\n十五、固定配方的晚决策监督结果读出\n'
        text+='另采24条箱形配对分支：9训练父组18样本、3验证父组6样本，4/5/6cm。世界模型权重不变，只用完整选项成功标签拟合固定C=.1的逻辑结果读出，非PPO、非JEPA自监督成功概率，也不宣称0.24秒物理想象预演完整7秒。\n'
        text+='原三种读出冻结后才执行16条round/triangular测试分支（8新父条件、2新种子）。H88/flat88使用各自预测的五个固定未来时间几何增量；因果基线只用当前观测和参数；固定绕行和高度规则同时比较。另在测试运行中、读取比较前冻结85维状态×策略交互基线，控制其44维原基线缺少交互的弱点；明确属于追加对照，保留原协议。\n'
        text+='同一配对库上的选择结果：'+'，'.join(f"{k} {v['successes']}/{v['conditions']}" for k,v in r['methods'].items())+'；可行选项事后上界'+str(r['oracle_feasible'])+'/8。上界读取实际结果，不能当成可部署策略。\n'
        text+='该结果是因果特征的配对库选择评价，不冒充新在线物理执行；H模型读出用L1预测，未使用top-down子目标评分，不能用它证明分层规划收益。头未获概率校准；两噪声簇和小训练集不足以建立总体显著优势。\n'
        live=T/'late_outcome_live_v1/summary.json'
        if live.exists():
            s=json.loads(live.read_text());text+=f"另两条事先指定的H模型监督读出闭环仿真：{s['success_trials']}/{s['trials']}成功，选择一致={s['all_choices_match']}，完整状态/任务/电机请求/施加力矩与对应库分支一致={s['all_full_trajectories_match']}。这验证了可执行衔接，不增加独立泛化条件。\n"
    environment=T/'runtime_environment_0723.json'
    if environment.exists():
        text+='\n十六、本次恢复时的环境变化\n'
        text+='07:23之后核验到GPU不可用：已加载NVIDIA内核驱动580.178.04与更新后的用户库580.196.07不匹配，NVML报错、两个Python环境均CUDA804。上述新仿真、预测和小型监督读出均在CPU完成；未重启电脑、未修改驱动，不把历史GPU训练误写成本次GPU运行。这也不是H-JEPA不能在该Linux内核运行的证据。详见runtime_environment_0723.json。\n'
    landing=T/'landing_mpc_summary.json'
    if landing.exists():
        r=json.loads(landing.read_text());text+='\n十七、进程内GPU恢复与真正长时状态风险MPC\n'
        text+='独立下载NVIDIA580.178.04官方包，只校验/解压，在本工作目录compute_lib中使用匹配已加载内核模块的计算库。通过LD_LIBRARY_PATH只给本任务进程选择，未运行安装器、未重启或改系统驱动。RTX3060 CUDA前后向及真实模型训练均成功；普通系统环境的178/196冲突仍存在。scripts/bruce_gpu_exec.py按已加载驱动选择库，避免日后重启到196模块还强制旧库。\n'
        text+='H与flat均从88轮追加3轮到91；使用旧138train/52val再加箱形校准18train/6val，合计156train/58val。测试从未拟合；角色变化在新协议中明确，不改旧研究记录。两个模型使用完全相同的3941训练/1487验证个完整57帧窗口，按1.5..4.8秒起点每100ms加末个完整窗口采样，所有成功失败回合都被覆盖，不补终端数据。分层各级首批梯度有限非零，GPU实训有日志和检查点。\n'
        text+='新控制读取H的20/40/80ms多速率观察状态预测，覆盖0.24/0.48/0.96秒。粗层只用训练集拟合的35维观察状态读出，再由URDF/native FK计算几何、近似接触支撑矩形和LIP捕获风险；不是使用旧异常几何探针。新增固定的倾角、碰撞、支撑/DCM、电机速度/角度风险与任务进展代价，组内层间子目标对齐，每0.24秒在≤2cm/s的COM速度偏置候选中反馈选择；起脚前比较跨越/绕行，起脚后不强行改策略或重置模型状态。\n'
        text+='32次冻结新种子评价：'+'，'.join(f"{k} {v['successes']}/{v['trials']}" for k,v in r['studies']['landing_mpc_frozen_v1'].items())+'。H长时76次与flat长时73次均实际使用0.96秒，没有短时退回或空参考兜底；所有模型仍选绕行，未建立条件策略切换和分层收益。只有两个噪声簇，不能作显著性推论。\n'
        text+='另两条验证组开发核对1成功1失败；事后追加8次同条件零偏置/仅选择消融1成功7失败，不把它算独立测试。8组策略都与完整H长时相同，完整反馈2成功、消融1成功；不能说去掉速度偏置就解决问题。H长时对高度规则与H短时都是各赢1/输1，其余6组同结果。\n'
        text+='零偏置分支没有后续命令干预，可核对完整长时预测：8条各自执行轨迹中，0.96秒后续右脚前/后缘X平均逐轨迹RMSE约4cm，接近本场景障碍厚度；基座X约3.4cm，接触二值准确率约93.75%。模型仍有可用动作预测，但此误差不支持可靠的落地风险排序；这不是相同观测下H/flat预测优劣的独立比较。详见landing_choice_only_ablation_v1/prediction_audit.json。\n'
        text+='H长时桌面同步推理/反馈候选计算中位约0.482s，p95约1.119s，超过0.24s规划间隔；视频按仿真时间编码，不能冒充实机实时执行。低层WBC500Hz继续运行于仿真时钟，电机/倾角/接触守卫未放宽，无基座外力，所有成功都另通过完整绕行和连续3s回稳检查。\n'
        text+='本轮新增42条9成功33失败，均evaluation_only导出。累计816源执行399成功417失败；新91轮模型和MPC仅研究入口，不替换此前v4默认88轮配置。原始失败、源码快照、模型/协议哈希、GPU恢复和配对前缀核验均保留。整体研究性能目标仍未达成，下一步应校验粗层物理状态一致性与落地接触事件，而不是在这组测试上继续扫增益或再拟合完整选项结果头。\n'
    (T/'研究证据与复现记录.txt').write_text(text)
    latest=T/'技能级预测与动作改进_20261205.txt'
    if latest.exists():
        with (T/'研究证据与复现记录.txt').open('a') as delivery:
            delivery.write('\n十八、技能条件世界模型与低层动作开发（后续阶段）\n'+latest.read_text())
    physical=T/'全层物理预测与碰撞前瞻_20261205.txt'
    if physical.exists():
        with (T/'研究证据与复现记录.txt').open('a') as delivery:
            delivery.write('\n十九、全层物理状态保留及全身风险验证\n'+physical.read_text())
    followup=T/'数据修正与新形状后续验证_20261205.txt'
    if followup.exists():
        with (T/'研究证据与复现记录.txt').open('a') as delivery:
            delivery.write('\n二十、决策数据修正、新形状探索和拒绝的控制变体\n'+followup.read_text())
    print(str(T/'研究证据与复现记录.txt'))


if __name__=='__main__':main()
