"""Summarize completed event verification without pooling replay success counts."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--followup', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    args = parser.parse_args()
    followup = args.followup.resolve()
    verification = args.verification.resolve()
    replay_report = relocate_recorded_paths(json.loads((followup / 'report.json').read_text()))
    scales = relocate_recorded_paths(json.loads((followup / 'feature_scale/report.json').read_text()))['results']
    original = relocate_recorded_paths(json.loads((verification / 'ablations.json').read_text()))['metrics']
    benchmark = relocate_recorded_paths(json.loads((verification / 'benchmark.json').read_text()))
    series = {
        'H original': original['hierarchical_event'],
        'H scaled': scales['hierarchy_latent_scaled'],
        'H scaled + shuffled': scales['hierarchy_shuffled_latent_scaled'],
        'Flat scaled': scales['flat_latent_scaled'],
        'Flat scaled + shuffled': scales['flat_shuffled_latent_scaled'],
    }
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    colors = ['#555555', '#2166ac', '#92c5de', '#b2182b', '#ef8a62']
    for ax, metric, title in zip(axes, ['foot_RMSE_m', 'time_MAE_s'],
                                ['Foot prediction RMSE (mm)', 'Event time MAE (ms)']):
        for i, ((label, rows), color) in enumerate(zip(series.items(), colors)):
            x = np.arange(1, 5) + (i - 2) * .15
            ax.bar(x, [r[metric] * 1000 for r in rows], width=.14, label=label, color=color)
        ax.set_xticks([1, 2, 3, 4], ['Event 1', 'Event 2', 'Event 3', 'Event 4'])
        ax.set_ylabel(title)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(ncol=3, fontsize=9)
    fig.suptitle('Development validation only: shared splits, unchanged targets\n'
                 'Shuffle independently within train / validation; no control success claim')
    for extension in ['png', 'pdf']:
        fig.savefig(followup / f'feature_scale_comparison.{extension}', dpi=170)
    plt.close(fig)

    replays = []
    for replay in replay_report['replays']:
        run = Path(replay['run'])
        result = relocate_recorded_paths(json.loads((run / 'result.json').read_text()))
        route = result['strategy']['type']
        audit = result.get('detour_route_audit', {})
        # The worker's generic outcome string also says crossing_success on bypass.
        # Classify by the executed strategy and independent horizontal audit.
        verified_bypass = bool(result['success'] and route == 'bypass'
                               and audit.get('horizontal_detour_verified'))
        if route == 'bypass' and not verified_bypass:
            raise ValueError('Bypass replay lacks a successful horizontal route audit')
        replays.append({**replay, 'executed_strategy': route,
                        'horizontal_bypass_verified': verified_bypass,
                        'video': str(run / 'execution.mp4')})
    summary = dict(replays=replays, independent_new_conditions=0,
                   all_primary_traces_identical=replay_report['all_primary_traces_identical'],
                   source_integrity=replay_report['source_integrity'],
                   latency=benchmark['groups'],
                   prediction_metrics={k: [{key: row[key] for key in
                       ['event', 'foot_RMSE_m', 'time_MAE_s', 'contact_accuracy']}
                       for row in rows] for k, rows in series.items()},
                   validation_is_development=True, control_improvement_demonstrated=False,
                   hierarchy_superiority_demonstrated=False, PPO=False, hardware=False,
                   whole_project_complete=False)
    (followup / 'verification_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    text = '''本轮补充验证已完成（不代表整个项目完成）

一、实现与物理等价性
原事件实现对同一次决策观测重复编码；新版本仅在一次决策内部复用冻结编码器输出。
16组架构/观测对的预测和评分逐项一致。相同条件下跨越97201、绕行97202各重放一次，物理轨迹和施加电机力矩均逐项一致，均成功。
绕行另通过全脚掌水平避障审计；原worker的通用outcome字符串为crossing_success，不据此把绕行记成跨越。策略及审计见verification_summary.json。
这两次为code等价性重放，独立新增条件数为0；不并入旧192回合或30回合的可靠性统计。

二、计算代价
CUDA同步、独占计时：H固定时域中位2.834ms，事件重复编码4.202ms，共享编码3.978ms。
共享编码相对旧事件实现约降5.34%，仍慢于固定时域。仅为桌面暖启动单次决策，不含宏选路、WBC、物理与logs，不表示整回合或真机实时性能；属于实现优化，不能独立作为方法创新证据。

三、分层表征与尺度
原事件读出改用同一H骨干的L1表征，或去掉视觉表征后重拟合，误差几乎不变。
按事件分别统计，H高层视觉特征跨观测变化很小；原标准差下限0.05压低了这些维度的作用。
仅用训练数据调整视觉维度标准化，保持物理/动作特征、目标、划分和ridge不变：
第三事件足端RMSE：原H14.38mm，调整后H10.50mm，调整后H打乱潜变量14.60mm；Flat5.74mm，Flat打乱15.24mm。
这支持尺度调整后视觉特征含有部分预测信息，但不能证明分层优于Flat，其他事件指标也并非全改善。
所有尺度及打乱对照仍为已用开发验证集，未增加独立测试、未重新训练骨干、未实际验证新读出的控制收益。

四、当前结论与后续边界
此前30回合中，事件H与固定H轨迹相同、模型调用数相同，参数跨决策复用为0；事件机制尚无新增控制收益。
本轮完成了等价性、计算代价、同骨干消融、去视觉、训练尺度与分区内打乱对照。
若继续完善论文方法证据，优先对表征进行输入敏感性/有效秩检查，并在训练/开发集选定修正后做冻结独立评价；不要靠调权重强行改变排序，也不重复堆相同成功样本。
新图feature_scale_comparison.png/pdf采用并排柱形，避免多条曲线互相覆盖。原始logs、模型、视频、NPZ、报告全部保留；无PPO、无真机连接。
'''
    (followup / 'record_40291dffefbb.txt').write_text(text)
    print(json.dumps({'report': str(followup / 'record_40291dffefbb.txt'),
                      'replays_verified': len(replays), 'new_independent_conditions': 0}))


if __name__ == '__main__':
    main()
