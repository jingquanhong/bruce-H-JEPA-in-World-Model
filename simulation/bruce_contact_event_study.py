"""Finite background development comparison; preserve every raw outcome.

Six new noise seeds on existing scene templates, five predeclared variants.
This is mechanism development, not an untouched new-shape or publication test.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
P = ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'
PYTHON = '/home/user/miniconda3/envs/nudt/bin/python'
VARIANTS = [('rule', 'rule', 'fixed'), ('fixed_h', 'hierarchy', 'fixed'),
            ('event_h', 'hierarchy', 'event_gate'), ('event_always_h', 'hierarchy', 'event_always'),
            ('event_flat', 'flat', 'event_gate')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def command(case, out):
    return ['python3', str(ROOT / 'simulation/bruce_gpu_exec.py'), PYTHON,
        str(ROOT / 'simulation/bruce_contact_event_sim.py'), '--arguments', case['arguments'],
        '--out', case['run'], '--method', case['method'], '--policy', case['policy'],
        '--models', str(P / 'common_capture_worldmodels_v1'), '--event-models', str(out / 'event_models'),
        '--route-models', str(P / 'macro_route_worldmodels_v1'), '--route-envelope', str(P / 'macro_route_envelope_v3')]


def prepare(out):
    folder = out / 'paired'; folder.mkdir(exist_ok=False)
    template = relocate_recorded_paths(json.loads((P / 'macro_route_frozen_v3/protocol.json').read_text()))['cases']
    cases = []
    for index in range(6):
        source = next(c for c in template if c['method'] == 'rule' and c['seed'] == 95001 + index)
        settings = relocate_recorded_paths(json.loads(Path(source['arguments']).read_text()))
        scene_source = Path(settings['obstacle_spec'])
        scene = folder / f'scene_{index:02d}.json'
        scene.write_bytes(scene_source.read_bytes())
        for variant, method, policy in VARIANTS:
            name = f'{variant}_s{97201+index}'
            run = folder / name
            args = folder / f'{name}_arguments.json'
            values = dict(settings, seed=97201+index, out=str(run), step_route='auto', obstacle_spec=str(scene))
            args.write_text(json.dumps(values, indent=2) + '\n')
            cases.append(dict(id=name, variant=variant, method=method, policy=policy, seed=97201+index,
                arguments=str(args), run=str(run), family=source['family'], width=source['width'],
                height=source['height'], expected_route=source['expected_route'], split='development_evaluation'))
    paths = list(ROOT.glob('simulation/bruce_*.py')) + list((ROOT / 'control').glob('*.py'))
    paths += list(folder.glob('*_arguments.json')) + list(folder.glob('scene_*.json'))
    for directory in [P / 'common_capture_worldmodels_v1', P / 'macro_route_worldmodels_v1']:
        paths += list(directory.glob('*/last.pt')) + [directory / 'protocol.json']
    for directory in [out / 'event_models', P / 'macro_route_envelope_v3']:
        paths += list(directory.glob('*.npz')) + [directory / 'protocol.json']
    paths += [Path(settings['initial_native_angles'])]
    for architecture, level in [('hierarchy', 3), ('flat', 1)]:
        paths.append(P.parent / 'bruce_hjepa_thesis_20261204' / f'physical_hierarchy_worldmodels_v2/{architecture}/l{level}_seed42/last.pt')
    hashes = {str(path): digest(path) for path in paths}
    plan = dict(cases=cases, frozen_sha256=hashes, planned_episodes=30, independent_noise_conditions=6,
        workers=3, role='Mechanism development on known scene families;not final unseen-shape proof',
        new_noise_seeds=list(range(97201, 97207)), controller_unchanged=True,
        event_score_weight='Fixed .2 mean squared tilt/.08 plus .1 excess joint speed over8rad/s',
        gate='At existing safe opportunities;phase change/mismatch/uncertainty/horizon expiry;no route switch during swing',
        uncertainty='90th validation absolute residual plus bootstrap spread;not certified coverage',
        trusted_thresholds=dict(max_time_margin_s=.25, max_foot_margin_m=.04),
        macro_models_fitted_to_rule_micro=True, combined_micro_distribution_shift_under_evaluation=True,
        backbones_not_total_capacity_matched=True, full_worldmodel_training_seeds=1,
        new_training_data_only_existing_development=True, original192_untouched=True,
        physical_guards_unchanged=True, PPO=False, hardware=False, whole_project_complete=False)
    write(out / 'plan.json', plan)
    snapshots = out / 'source_snapshot'
    for path in paths:
        if path.suffix == '.py':
            target = snapshots / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(path.read_bytes())
    return plan


def check_inputs(plan):
    changed = [p for p, h in plan['frozen_sha256'].items() if digest(p) != h]
    if changed:
        raise ValueError(f'Frozen inputs changed: {changed}')


def one(case, out):
    log = out / 'paired' / f"{case['id']}.log"
    status = out / 'paired' / f"{case['id']}_status.json"
    if status.exists():
        previous = relocate_recorded_paths(json.loads(status.read_text()))
        if previous['returncode'] == 0 and (Path(case['run']) / 'result.json').exists():
            return previous
        raise ValueError('Previous software failure requires inspection;do not silently replay')
    if Path(case['run']).exists():
        interrupted = Path(case['run'] + f'_interrupted_{time.time_ns()}')
        Path(case['run']).rename(interrupted)
    if log.exists():
        log.rename(log.with_suffix(f'.interrupted_{time.time_ns()}.log'))
    cmd = command(case, out)
    write(out / 'paired' / f"{case['id']}_executed_command.json", cmd)
    started = time.monotonic()
    with log.open('x') as stream:
        try:
            run = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                timeout=1800, env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            code = run.returncode
        except subprocess.TimeoutExpired:
            code = 124
    result = Path(case['run']) / 'result.json'
    d = relocate_recorded_paths(json.loads(result.read_text())) if result.exists() else {}
    row = dict(case, returncode=code, result_present=result.exists(), success=d.get('success'),
        outcome=d.get('outcome', 'software_error'), execution_wall_s=time.monotonic()-started,
        software_error=code != 0 or not result.exists())
    write(status, row)
    return row


def report(out, rows):
    from bruce_step_delivery import audit, archive
    report_folder = out / 'report'
    report_folder.mkdir(exist_ok=False)
    audited = []
    for case in rows:
        if case['software_error']:
            continue
        row = audit(case)
        run = Path(case['run'])
        result = relocate_recorded_paths(json.loads((run / 'result.json').read_text()))
        row['event_counts'] = result['strategy']['contact_event_counts']
        row['macro_route'] = relocate_recorded_paths(json.loads((run / 'macro_route_decisions.jsonl').read_text().splitlines()[0]))
        policy_path = run / 'contact_event_policy.jsonl'
        events = [json.loads(line) for line in policy_path.read_text().splitlines()] if policy_path.exists() else []
        row['event_policy'] = events
        row['observed_contact_events'] = sum(e['type'] == 'observed_contact_event' for e in events)
        row['forecast_wall_s'] = [e['wall_s'] for e in events if e.get('evaluate')]
        audited.append(row)
    groups = {}
    for variant, _, _ in VARIANTS:
        rr = [r for r in audited if r['variant'] == variant]
        groups[variant] = dict(successes=sum(r['success'] for r in rr), trials=len(rr),
            model_calls=sum(r['event_counts']['model_calls'] for r in rr),
            parameter_reuses=sum(r['event_counts']['parameter_reuses'] for r in rr),
            note='Logged wall time includes encoding and logging;parallel-run latency is descriptive only')
    comparisons = {}
    for other in ['fixed_h', 'event_always_h', 'event_flat', 'rule']:
        pairs = []
        for seed in range(97201, 97207):
            h = next((r for r in audited if r['seed'] == seed and r['variant'] == 'event_h'), None)
            b = next((r for r in audited if r['seed'] == seed and r['variant'] == other), None)
            if h and b:
                pairs.append((h['success'], b['success']))
        comparisons[other] = dict(paired_conditions=len(pairs), wins=sum(h and not b for h,b in pairs),
            losses=sum(b and not h for h,b in pairs), ties=sum(h==b for h,b in pairs),
            role='Small development paired comparison;not confirmatory superiority/equivalence')
    archive_result = archive([r for r in rows if not r['software_error']], report_folder, 'test_development_contact_events')
    result = dict(groups=groups, comparisons=comparisons, results=audited, all_status=rows,
        archive=archive_result, role='Development evaluation, raw successes and failures retained',
        combined_route_and_event_micro=True, full_top_down_HJEPA=False, not_WARP_JEPA=True,
        calibrated_safety_probability=False, pristine_shape_generalization=False,
        planning_latency_benchmark_complete=False, original192_unchanged=True,
        whole_project_complete=False, PPO=False, hardware=False)
    write(report_folder / 'report.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = [v[0] for v in VARIANTS]
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for i, label in enumerate(labels):
        g = groups[label]
        ax.bar(i, g['successes']/max(g['trials'], 1), color=['#7d858b','#467db7','#b65b30','#8762a0','#c39d35'][i])
        ax.text(i, g['successes']/max(g['trials'],1)+.025, f"{g['successes']}/{g['trials']}", ha='center')
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(0,1.15), ylabel='Qualified success rate',
        title='Contact-event mechanism development;6paired known-scene conditions')
    fig.savefig(report_folder / 'development_success.png', dpi=180);plt.close(fig)
    fitted = relocate_recorded_paths(json.loads((out / 'event_models/protocol.json').read_text()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for architecture, marker in [('hierarchy','o'),('flat','s')]:
        m = fitted['metrics'][architecture]
        axes[0].plot(range(1,5), [r['time_MAE_s']*1000 for r in m], marker=marker, label=architecture)
        axes[1].plot(range(1,5), [r['foot_RMSE_m']*1000 for r in m], marker=marker, label=architecture)
    for ax in axes:
        ax.set(xlabel='Next confirmed contact change', xticks=range(1,5));ax.legend();ax.grid(alpha=.25)
    axes[0].set(ylabel='Timing MAE (ms)', title='Existing validation events')
    axes[1].set(ylabel='Foot position RMSE (mm)', title='Event state prediction')
    fig.savefig(report_folder / 'event_validation.png', dpi=180);plt.close(fig)
    (report_folder / 'results_notes.txt').write_text('接触事件机制开发对照\n'+json.dumps(groups, ensure_ascii=False,indent=2)+'\n'
        '六个新噪声种子、五种方案，共30回合；沿用已研究的场景族，属于开发评价，不是全新形状证明。\n'
        '所有物理检查不变；初始宏模型自主选择跨越/绕行，动作过程中不换路线，只在已有安全决策点重选参数。\n'
        '事件读出学习下一次接触改变的时刻与状态；仍保留原固定时域长预测，不是原论文完整上层子目标规划或WARP。\n'
        '可信度只控制参数重选时机，不能作为安全概率；若没有减少预测调用或未提高成功率，如实报告。\n'
        '并行运行的规划耗时只是描述，尚未完成独占顺序计时。宏预测训练时是规则微执行，本批评估组合后分布变化。\n'
        '旧真机辅助通过原混合域读出参与；事件头本身只拟合既有仿真数据，不新增真机数据。\n'
        '所有成功失败原始NPZ、视频、命令及审计保留；不与旧192回合合并，不代表整个项目完成。\n')
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args();out=args.out.resolve()
    if not out.is_relative_to((ROOT).parent) or not (out / 'event_models/protocol.json').exists():
        raise ValueError('Workspace and completed event models required')
    if args.resume:
        plan = relocate_recorded_paths(json.loads((out / 'plan.json').read_text()))
    else:
        plan = prepare(out)
    check_inputs(plan)
    def status(stage, **values):
        write(out / 'status.json', dict(stage=stage,pid=os.getpid(),planned_episodes=30,
            PPO=False,hardware=False,whole_project_complete=False,**values))
    try:
        if shutil.disk_usage(out).free < 10*1024**3:
            raise ValueError('Less than10GiB available;retain all previous artifacts')
        status('paired_development_running',completed=0)
        rows=[];iterator=iter(plan['cases']);failed=False
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending={pool.submit(one,c,out):c for c in [next(iterator),next(iterator),next(iterator)]}
            while pending:
                finished,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in finished:
                    pending.pop(future)
                    row=future.result();rows.append(row);failed|=row['software_error']
                    check_inputs(plan)
                    status('paired_development_running',completed=len(rows),software_errors=sum(r['software_error'] for r in rows))
                    case=next(iterator,None) if not failed else None
                    if case:
                        pending[pool.submit(one,case,out)]=case
        write(out / 'paired/summary.json',dict(results=rows,source_integrity=True,software_errors=sum(r['software_error'] for r in rows)))
        if failed:
            status('stopped_software_error',completed=len(rows),raw_data_retained=True)
            return
        status('auditing_exporting',completed=len(rows))
        groups=report(out,rows)
        check_inputs(plan)
        status('completed_development',completed=len(rows),groups=groups,report=str(out/'report/report.json'))
    except BaseException as error:
        status('failed',error=str(error),traceback=traceback.format_exc(),raw_data_retained=True)
        raise


if __name__=='__main__':
    main()
