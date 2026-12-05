"""Write a factual continuation report for the support/landing studies."""
import hashlib,json
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    suites=['observed_contact_terminal_development_v1','support_relative_development_v1',
            'support_relative_paired_development_v1','support_relative_confirmation_v1',
            'support_relative_height_handoff_v1','support_relative_handoff_confirmation_v1']
    reports={s:json.loads((T/s/'statistics.json').read_text()) for s in suites}
    for s,r in reports.items():
        if not r['source_integrity']:raise ValueError('Incomplete audit '+s)
        if s!='support_relative_development_v1' and not r['all_causal_control_prefixes_equal']:
            raise ValueError('Causal-prefix failure '+s)
    final=reports['support_relative_handoff_confirmation_v1'];methods=final['methods']
    old=json.loads((T/'route_geometry_fresh_v1/protocol.json').read_text())['frozen_sha256']
    changes=[p for p,h in old.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    if changes:raise ValueError('Original default/source changed '+str(changes))
    inventory=json.loads((T/'research_inventory.json').read_text())
    now=datetime.now().astimezone().isoformat()
    count=sum(r['trials'] for r in reports.values());successes=sum(r['successes'] for r in reports.values())
    title='支撑参考修正与落地回稳_20261205.txt'
    lines=[f'仿真接续成果，更新时间{now}',
        '范围：旧任务优先；仅本地仿真和数据证据。无PPO、无模型训练、无真机连接或采集。',
        '研究整体未完成。以下是解析底层控制改进，不是H-JEPA学习收益；旧默认及旧失败记录保留。','',
        '1. 诊断与实现',
        '自适应第一脚落点会偏离原预览脚印；第二次单脚支撑仍按原重心位置反馈，会产生不一致的前后调节。新候选只把第二次单支撑的前向COM位置反馈参考移到观测支撑脚坐标，保留原速度/加速度、足端轨迹、增益、接触和电机限制。',
        '落地后的旧measured_stop将当时的向上速度带进垂直参考；新增组合候选只改用已有planned_hold，保持计划高度并将期望垂直速度归零。不是改变物理状态或施加外部支撑。',
        '此前仅替换回稳CoP的observed_contact_terminal候选0/1失败，没有改善，明确拒绝推广。','',
        '2. 完整对照与限制',
        '第一次与历史视频比较：候选3/4、旧记录2/4，但深度观测存在差异、3组干预前物理前缀不一致，不作为控制因果收益。raw depth及包络差异另存archived_render_comparison.json；渲染差异原因未确定。',
        '同环境重跑四个旧开发条件：原2/4、支撑参考候选3/4，赢1输0；3.5s前深度/传感器/状态/指令逐项一致。',
        '第一批新噪声45001..4×两种形状：原4/8、支撑参考6/8，赢2输0；两次改善同属45002噪声簇，不是两个独立随机种子收益。',
        '垂直收尾事后单因素4条：仅支撑参考2/4、组合3/4，赢1输0；两条已知失败和两条成功回归，不当成新泛化。',
        f"第二批新噪声46001..4×两种形状：原{methods['baseline']['successes']}/8、仅支撑参考{methods['support_relative']['successes']}/8、组合{methods['planned_height']['successes']}/8。",
        f"组合对原方案赢{final['paired_wins']}输{final['paired_losses']}；垂直收尾对仅支撑参考赢{final['vertical_handoff_ablation']['wins']}输{final['vertical_handoff_ablation']['losses']}。",
        '两批新种子均在对应协议冻结后运行；形状为已研究的low_arch/opposed_wedges，物理宽10cm、侧偏13.5cm、厚5cm、高4cm。不是未见形状测试，也不是50cm宽梁绕行验证。',
        '每批有4个独立噪声簇；同种子下的形状结果相关。尚未建立统计上可靠的普遍优势，不因小样本成功率直接推广默认。',
        'RGB存档中有极少数像素1灰度级差异，严格全模态逐像素相等检查未通过，结果保留。该规则控制器observe为no-op，不读取RGB；实际控制输入的深度、传感器、状态和指令前缀均逐项一致。不得把此结果用于声称视觉JEPA对照等价。','',
        '3. 成功条件与数据',
        '成功仍要求完整脚底和机身到障碍远侧、无碰撞、连续3秒站稳；成功绕行额外通过1ms整脚底水平路径审核。全部物理执行根控制力为零，原倾角/速度/接触/力矩守卫不变。',
        f'本接续阶段共{count}个源执行目录：成功{successes}、失败{count-successes}；包含配对、复现和事后诊断，不是同数量的独立场景。全部成功/失败均导出，六个新HDF5仅供评价，禁止混入拟合。',
        f"累计去重导出{inventory['unique_exported_physical_runs']}个源执行目录，成功{inventory['unique_success_runs']}、失败{inventory['unique_failure_runs']}。",
        '原视频、原始无损RGB、深度、500Hz传感器/状态/电机目标、接触诊断、物理标签、源码快照及哈希全部保留。',
        '六份数据卡片已逐回合标明新支撑反馈、垂直模式与末端覆盖配置。现有11维controller profile尚不含新支撑反馈开关；未来拟合新控制器时须显式扩展，不再把不同控制器混为同一条件。',
        '新增支撑参考3项单元测试通过；物理配对前缀、零基座力、足底绕行和数据对齐另有逐回合审计。',
        '视频：support_relative_confirmation_v1/media/low_arch_s45002_control_comparison.mp4，选定改善案例；图：同目录control_comparison.png。视频明确标注失败结束，不把末帧冻结伪装成站稳。','',
        '最终三版本视频：support_relative_handoff_confirmation_v1/media/wedges_s46001_three_controller_comparison.mp4；展示原方案成功、仅支撑修正失败、组合成功，保留中间候选回归失败。','',
        '4. 未完成工作与后续',
        '仍缺宽居中障碍的侧向多步绕行、可靠连续高层重规划、足端/接触长时预测和H-JEPA增量收益；原2cm预测门槛仍失败。底层改进没有解决这些研究问题。',
        '后续先在固定控制器下补齐可靠动作/回稳，再对比高层策略；不继续盲目改奖励或训练PPO。',
        '下一次真正训练时按已记录要求渐进加入本地旧真机有效片段，并保留同预算纯仿真对照；不新增真机越障采集、不连接真机。','',
        '复现/核验入口：',
        'nudt/bin/python scripts/bruce_support_relative_report.py --stage handoff_confirmation',
        'nudt/bin/python scripts/bruce_research_inventory.py',
        '已存在输出目录禁止覆盖，物理重跑须另设新目录和协议；不能直接重复启动已有suite。']
    (T/title).write_text('\n'.join(lines)+'\n')
    evidence=dict(updated_at=now,report=str(T/title),stages={s:{k:r[k] for k in ['trials','successes','dataset','dataset_frames']} for s,r in reports.items()},
        primary_new_noise_methods=methods,primary_paired_wins=final['paired_wins'],primary_paired_losses=final['paired_losses'],
        original_default_frozen_sources_unchanged=True,default_promoted=False,learned_superiority_claim=False,
        model_training=False,hardware=False,PPO=False,whole_project_complete=False)
    (T/'support_followup_delivery_verification.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    note=(f"最新接续{now}：支撑参考/收尾对照完成；本阶段{count}源{successes}S{count-successes}F，累计{inventory['unique_exported_physical_runs']}源。"
          f"新46001..4三方法原{methods['baseline']['successes']}/8、support{methods['support_relative']['successes']}/8、组合{methods['planned_height']['successes']}/8；"
          f"组合对原赢{final['paired_wins']}输{final['paired_losses']}，只限已见两窄形状/4噪声簇，不当H-JEPA收益或宽梁绕行。"
          '旧默认全部冻结源未变，无PPO、无模型训练、无硬件；下一轮训练加入旧真机有效片段的要求保留。'
          f'六个新评价集成功失败均导出；无后台作业。详见{T/title}。整体未完成。\n\n')
    for path in [ROOT/'BRUCE越障_接续记录.txt',T/'当前工作总览_20261205.txt']:
        path.write_text(note+path.read_text())
    status=T/'project_status.json';d=json.loads(status.read_text())
    d.update(updated_at=now,status='Support/landing paired studies archived; research performance goals remain open',
        active_jobs=[],paused_by_user=False,latest_delivery=str(T/title),overall_complete=False)
    status.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(evidence,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
