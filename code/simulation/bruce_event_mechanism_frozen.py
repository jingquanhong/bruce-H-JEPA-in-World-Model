"""Finite paired held-out-shape evaluation after development-only scale repair.

No tuning after test outcomes, no reruns until a positive result. Every outcome
is audited, exported, and used only for reporting frozen prediction/control tests.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from bruce_contact_event_study import digest, write

ROOT = Path(__file__).resolve().parents[1]
P = ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'
PYTHON = '/home/user/miniconda3/envs/nudt/bin/python'
VARIANTS = [
    ('rule', 'rule', 'fixed', 'hierarchy'),
    ('fixed_h', 'hierarchy', 'fixed', 'hierarchy'),
    ('original_h', 'hierarchy', 'event_gate', 'hierarchy'),
    ('scaled_h', 'hierarchy', 'event_gate', 'hierarchy'),
    ('scaled_l1', 'hierarchy', 'event_gate', 'l1'),
    ('physical_h', 'hierarchy', 'event_gate', 'physical'),
    ('scaled_flat', 'flat', 'event_gate', 'hierarchy'),
]


def geometry(index, height, width):
    near, depth = .08, .05
    parts = []
    # Four composite constructions, specified before test execution. Their
    # part lists (not just names) are checked against the fitting collections.
    def box(x, y, z, sx, sy, sz):
        parts.append(dict(kind='box', position=[x, y, z], size=[sx, sy, sz]))
    if index == 0:
        name = 'paired_offset_portals_event_v2'
        for i, x in enumerate([near + depth*.10, near + depth*.90]):
            h = height * (1. if i == 0 else .78)
            box(x, 0, h*.91, depth*.20, width, h*.18)
            for y in [-width*.43, width*.43]:
                box(x, y, h*.41, depth*.20, width*.14, h*.82)
    elif index == 1:
        name = 'opposed_roof_piers_event_v2'
        for sign in [-1, 1]:
            y0, y1 = (-width/2, 0) if sign < 0 else (0, width/2)
            x0, x1 = near, near + depth
            peak = near + depth * (.25 if sign < 0 else .75)
            vertices = [[x, y, z] for y in [y0, y1]
                        for x, z in [(x0, 0), (x1, 0), (peak, height)]]
            parts.append(dict(kind='convex', vertices=vertices))
        box(near+depth/2, 0, height*.10, depth, width, height*.20)
    elif index == 2:
        name = 'asymmetric_channel_cap_event_v2'
        box(near+depth/2, 0, height*.10, depth, width, height*.20)
        for y, h, x in [(-width*.31, height, near+depth*.28),
                        (width*.26, height*.72, near+depth*.72)]:
            box(x, y, h/2, depth*.56, width*.27, h)
        box(near+depth/2, 0, height*.82, depth*.32, width*.35, height*.16)
    elif index == 3:
        name = 'alternating_capped_serpentine_event_v2'
        for i in range(9):
            h = height * [1., .55, .82][i % 3]
            length = depth * .56
            x = near+length/2 if i % 2 == 0 else near+depth-length/2
            box(x, -width/2+(i+.5)*width/9, h/2, length, width/9, h)
        box(near+depth/2, 0, height*.07, depth, width, height*.14)
    else:
        raise ValueError('Unknown predeclared shape')
    vertices = []
    from itertools import product
    for part in parts:
        if part['kind'] == 'box':
            vertices.extend(np.asarray(part['position']) +
                np.asarray(list(product([-1, 1], repeat=3)))*np.asarray(part['size'])/2)
        else:
            vertices.extend(part['vertices'])
    v = np.asarray(vertices)
    envelope = dict(near=float(v[:, 0].min()), far=float(v[:, 0].max()),
                    height=float(v[:, 2].max()), width=float(np.ptp(v[:, 1])),
                    y_min=float(v[:, 1].min()), y_max=float(v[:, 1].max()))
    return dict(schema='fixed_obstacle_parts_v1', family=name, parts=parts, envelope=envelope,
                source='Frozen physics construction only; planner receives rendered depth')


def parts_identity(scene):
    return json.dumps(scene['parts'], sort_keys=True, separators=(',', ':'))


def fitting_geometry():
    protocol = relocate_recorded_paths(json.loads((P/'common_capture_worldmodels_v1/protocol.json').read_text()))
    collections = list(map(Path, protocol['collections']))
    collections.append(P/'macro_route_collection_v1')
    identities, paths, seeds = set(), [], set()
    for folder in collections:
        p = folder/'protocol.json'
        paths.append(p)
        for case in relocate_recorded_paths(json.loads(p.read_text()))['cases']:
            seeds.add(case['seed'])
            args_path = Path(case['arguments'])
            paths.append(args_path)
            args = relocate_recorded_paths(json.loads(args_path.read_text()))
            scene = args.get('obstacle_spec')
            if scene:
                path = Path(scene)
                identities.add(parts_identity(relocate_recorded_paths(json.loads(path.read_text()))))
                paths.append(path)
    return identities, paths, seeds


def prepare(out, representation):
    out.mkdir(exist_ok=False)
    paired = out/'paired'
    paired.mkdir()
    diagnostics = relocate_recorded_paths(json.loads((representation/'report.json').read_text()))
    if not diagnostics['development_only'] or not diagnostics['fit_uses_no_outcome_labels']:
        raise ValueError('Expected development-only fit')
    preflight = relocate_recorded_paths(json.loads((representation/'runtime_preflight.json').read_text()))
    if not preflight['fixed_time_predictions_bit_identical_after_adapter'] or not all(
            row['bit_identical_to_direct_feature_control'] for row in preflight['event_feature_checks']):
        raise ValueError('Feature adapter preflight did not pass')
    if any(digest(path)!=h for path,h in diagnostics['frozen_sha256'].items()):
        raise ValueError('Representation-fitting inputs changed')
    training_shapes, fit_paths, fit_seeds = fitting_geometry()
    templates = relocate_recorded_paths(json.loads((P/'contact_event_study_v1/plan.json').read_text()))['cases']
    cases = []
    for index in range(8):
        source = next(c for c in templates if c['variant']=='rule' and c['seed']==97201+index%6)
        settings = relocate_recorded_paths(json.loads(Path(source['arguments']).read_text()))
        height, width = (.04 if index%2 == 0 else .06), (.5 if index < 4 else .3)
        seed = 98131 + index
        if seed in fit_seeds:
            raise ValueError('Test noise seed was used during fitting')
        spec = geometry(index//2, height, width)
        if parts_identity(spec) in training_shapes:
            raise ValueError('Test part construction appeared in readout fitting')
        scene = paired/f'scene_{index:02d}.json'
        write(scene, spec)
        for variant, method, policy, feature in VARIANTS:
            name = f'{variant}_s{seed}'
            run = paired/name
            arguments = paired/f'{name}_arguments.json'
            write(arguments, dict(settings, seed=seed, out=str(run), height=height,
                obstacle_width=width, obstacle_spec=str(scene), step_route='auto'))
            cases.append(dict(id=name, variant=variant, method=method, policy=policy,
                feature=feature, seed=seed, arguments=str(arguments), run=str(run),
                family=spec['family'], width=width, height=height,
                expected_route='cross' if height==.04 else 'bypass', split='test_frozen'))
    paths = list(ROOT.glob('simulation/bruce_*.py')) + list((ROOT/'control').glob('*.py'))
    paths += list(paired.glob('*.json')) + fit_paths + [representation/'report.json', representation/'runtime_preflight.json']
    for folder in [representation/'models', P/'common_capture_worldmodels_v1',
                   P/'macro_route_worldmodels_v1', P/'macro_route_envelope_v3']:
        paths += [p for p in folder.rglob('*') if p.is_file() and p.suffix in {'.pt','.npz','.json'}]
    for architecture, level in [('hierarchy',3),('flat',1)]:
        paths.append(P.parent/'bruce_hjepa_thesis_20261204'/f'physical_hierarchy_worldmodels_v2/{architecture}/l{level}_seed42/last.pt')
    paths += [Path(settings['initial_native_angles']), P/'reliability64_report_v1/report.json']
    frozen = {str(p.resolve()): digest(p) for p in paths}
    plan = dict(cases=cases, frozen_sha256=frozen, representation=str(representation),
        planned_episodes=len(cases), paired_conditions=8, workers=3,
        hypothesis='Train-only scale repair makes frozen event representations informative; test prediction and control separately',
        scope='Four predeclared new composite constructions excluded from readout fitting, two heights; not arbitrary-shape or full-backbone OOD proof',
        selection='No validation or test success labels used to select repaired heads; all fixed controls evaluated',
        primary_prediction='Third observed contact foot RMSE on the same rule-run observations',
        primary_control='Paired qualified success scaled_h versus original_h; report all variants',
        zero_visual_scope='Event head only; fixed-time and macro predictors remain active',
        matched_l1_scope='Same H backbone level1 replaces event latent only; fixed-time and macro unchanged',
        independent_full_backbone_seeds=1, bootstrap_heads_not_independent_backbones=True,
        event_weights_thresholds_and_physical_guards_unchanged=True,
        extra_samples_until_positive_result=False, no_backbone_retraining=True,
        original192_untouched=True, PPO=False, hardware=False, whole_project_complete=False)
    write(out/'plan.json', plan)
    for path in paths:
        if path.suffix=='.py':
            target=out/'source_snapshot'/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
    return plan


def check(plan):
    changed = [path for path, h in plan['frozen_sha256'].items() if digest(path)!=h]
    if changed:
        raise ValueError('Frozen sources/weights changed: '+repr(changed))


def execute(case, out, representation):
    status=out/'paired'/f"{case['id']}_status.json"
    if status.exists():
        row=relocate_recorded_paths(json.loads(status.read_text()))
        if row['returncode']==0 and (Path(case['run'])/'result.json').exists():
            return row
        raise ValueError('Recorded software failure requires inspection, not silent rerun')
    if Path(case['run']).exists():
        Path(case['run']).rename(Path(case['run']+f'_interrupted_{time.time_ns()}'))
    log=out/'paired'/f"{case['id']}.log"
    if log.exists():log.rename(log.with_suffix(f'.interrupted_{time.time_ns()}.log'))
    cmd=['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,
         str(ROOT/'simulation/bruce_event_feature_sim.py'),'--arguments',case['arguments'],
         '--out',case['run'],'--method',case['method'],'--policy',case['policy'],
         '--event-feature-mode',case['feature'],'--models',str(P/'common_capture_worldmodels_v1'),
         '--event-models',str(representation/'models'/case['variant']),
         '--route-models',str(P/'macro_route_worldmodels_v1'),
         '--route-envelope',str(P/'macro_route_envelope_v3')]
    write(out/'paired'/f"{case['id']}_executed_command.json",cmd)
    begin=time.monotonic()
    with log.open('x') as stream:
        try:
            rc=subprocess.run(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                timeout=1800,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')).returncode
        except subprocess.TimeoutExpired:
            rc=124
    path=Path(case['run'])/'result.json'
    result=relocate_recorded_paths(json.loads(path.read_text())) if path.exists() else {}
    row=dict(case,returncode=rc,result_present=path.exists(),success=result.get('success'),
        outcome=result.get('outcome','software_error'),execution_wall_s=time.monotonic()-begin,
        software_error=rc!=0 or not path.exists())
    write(status,row)
    return row


def report(out, rows, representation):
    from bruce_step_delivery import audit, archive
    report_folder=out/'report'
    report_folder.mkdir(exist_ok=False)
    audited=[audit(case) for case in rows if not case['software_error']]
    groups={}
    for variant,_,_,_ in VARIANTS:
        rr=[r for r in audited if r['variant']==variant]
        groups[variant]=dict(successes=sum(r['success'] for r in rr),trials=len(rr),
            crossing_successes=sum(r['success'] and r['route']=='cross' for r in rr),
            verified_bypass_successes=sum(r['success'] and r['route']=='bypass' for r in rr),
            failures_by_outcome=dict(Counter(r['outcome'] for r in rr if not r['success'])))
    comparisons={}
    for variant,_,_,_ in VARIANTS:
        if variant=='scaled_h':continue
        pairs=[]
        for seed in sorted({r['seed'] for r in audited}):
            h=next(r for r in audited if r['seed']==seed and r['variant']=='scaled_h')
            b=next(r for r in audited if r['seed']==seed and r['variant']==variant)
            pairs.append((h['success'],b['success']))
        wins=sum(h and not b for h,b in pairs);losses=sum(b and not h for h,b in pairs)
        n=wins+losses
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
        comparisons[variant]=dict(wins=wins,losses=losses,ties=len(pairs)-n,paired_conditions=len(pairs),
            exact_two_sided_p=p,exploratory_multiple_comparisons=True)
    exported=archive(rows,report_folder,'test_frozen_event_mechanism')
    # Prediction evaluation uses a common independent rule trajectory bank for
    # all heads; targets are evaluated after execution and never fed online.
    from bruce_event_prediction_test import evaluate
    predictions=evaluate(rows,representation,report_folder)
    write(report_folder/'report.json',dict(groups=groups,comparisons=comparisons,results=audited,
        archive=exported,prediction_test=predictions,source_integrity=True,
        whole_project_complete=False,PPO=False,hardware=False,
        independent_full_backbone_seeds=1,scope='Frozen bounded study; report absence of gains too'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=list(groups)
    fig,ax=plt.subplots(figsize=(11,4),constrained_layout=True)
    ax.bar(labels,[groups[k]['successes']/groups[k]['trials'] for k in labels])
    for i,k in enumerate(labels):
        g=groups[k];ax.text(i,g['successes']/g['trials']+.025,f"{g['successes']}/{g['trials']}",ha='center')
    ax.set(ylim=(0,1.15),ylabel='Qualified success',title='Frozen shape/seed test; all guards unchanged')
    fig.savefig(report_folder/'control_comparison.png',dpi=170);plt.close(fig)
    lines=['冻结新组合形状机制验证（不代表整个项目完成）',json.dumps(groups,ensure_ascii=False,indent=2),
        '8组配对条件、7版本、56物理回合。未按成功率追加样本。跨越与水平绕行分别审计。',
        '所有成功失败视频、原始传感与电机记录、实际执行命令保留，并导出HDF5。',
        '预测测试对所有读出使用同一批规则运行观测；所有目标截断于下一未知动作或终止，无失败补帧。',
        '事件消融只替换事件头，固定时域与宏模型保持原版，不能解释成整个系统完全去掉视觉。',
        '修正前后的预测误差与控制成功率分别报告；预测改善不自动构成规划改善。',
        '新组合几何排除于新读出拟合；不声称原骨干从未见过相似几何，更不声称任意障碍泛化。',
        '此报告无论支持或不支持H分层增益均保留；单骨干种子不足以证明跨训练种子稳定增益。',
        '无PPO、无真机。完整结果见report.json及prediction_test.json。']
    (report_folder/'results_notes.txt').write_text('\n'.join(lines)+'\n')
    return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--representation',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.out.resolve();representation=args.representation.resolve()
    if not out.is_relative_to((ROOT).parent) or not representation.is_relative_to((ROOT).parent):
        raise ValueError('Workspace outputs required')
    plan=relocate_recorded_paths(json.loads((out/'plan.json').read_text())) if args.resume else prepare(out,representation)
    if plan['representation']!=str(representation):raise ValueError('Representation changed on resume')
    def status(stage,**values):
        write(out/'status.json',dict(stage=stage,pid=os.getpid(),planned_episodes=56,
            PPO=False,hardware=False,whole_project_complete=False,**values))
    try:
        check(plan)
        if shutil.disk_usage(out).free<12*1024**3:raise ValueError('Insufficient storage for raw data')
        rows=[];iterator=iter(plan['cases']);failed=False
        status('frozen_physics_running',completed=0)
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending={pool.submit(execute,c,out,representation):c for c in [next(iterator),next(iterator),next(iterator)]}
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future);row=future.result();rows.append(row);failed|=row['software_error']
                    check(plan)
                    status('frozen_physics_running',completed=len(rows),software_errors=sum(r['software_error'] for r in rows))
                    case=next(iterator,None) if not failed else None
                    if case:pending[pool.submit(execute,case,out,representation)]=case
        write(out/'summary.json',dict(results=rows,source_integrity=True,software_errors=sum(r['software_error'] for r in rows)))
        if failed:
            status('stopped_software_error',completed=len(rows),raw_data_retained=True);return
        status('auditing_exporting_and_independent_prediction',completed=len(rows))
        groups=report(out,rows,representation)
        check(plan)
        status('completed',completed=len(rows),groups=groups,report=str(out/'report/report.json'))
    except BaseException as error:
        status('failed',error=str(error),traceback=traceback.format_exc(),raw_data_retained=True)
        raise


if __name__=='__main__':main()
