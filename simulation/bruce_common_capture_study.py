"""Grouped common-start option collection and matched physical comparison."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
from bruce_step_study import ROOT, T, PYTHON, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('collect', 'evaluate'), required=True)
    parser.add_argument('--models', type=Path)
    parser.add_argument('--count', type=int, default=8)
    parser.add_argument('--seed-start', type=int, default=91401)
    args = parser.parse_args(); out = args.out.resolve()
    if not out.is_relative_to((ROOT).parent): raise ValueError('Workspace outputs required')
    if args.stage == 'evaluate' and args.models is None: raise ValueError('Models required')
    out.mkdir(exist_ok=False)
    template_path = T / 'wide_prepared_frozen_v4/wide_s58001/arguments.json'
    template = relocate_recorded_paths(json.loads(template_path.read_text()))
    template.update(pre_balance_height_change_m=0., cross_forward_capture_margin=0.,
        cross_heel_clearance_m=.008, cross_preparation_duration_s=1.2,
        clearance=.02, bypass_side_padding_m=.035, duration=90.)
    from bruce_pristine_shapes_study import geometry
    sys.path.insert(0, str(ROOT / 'control'))
    from obstacle_shapes import shape_spec
    cases = []
    families = ['crenellated_bridge_v1', 'zigzag_chain_v1', 'triple_window_frame_v1']
    for i in range(args.count):
        seed = args.seed_start + i
        routes = [('cross', .04), ('bypass', .06)] if args.stage == 'collect' else [('auto', .04 if i % 2 == 0 else .06)]
        for route, height in routes:
            width = .5 if args.stage == 'collect' or i < 6 else .3
            family = 'box' if args.stage == 'collect' else families[(i // 2) % 3]
            spec = shape_spec('box', width=width) if family == 'box' else geometry(family, width)
            for part in spec['parts']:
                part['position'][2] *= height / .04; part['size'][2] *= height / .04
            spec['envelope']['height'] = height
            scene = out / f'{route}_s{seed}_scene.json'; scene.write_text(json.dumps(spec, indent=2) + '\n')
            for method in (['collect'] if args.stage == 'collect' else ['rule', 'flat', 'hierarchy']):
                name = f'{route}_s{seed}_{method}'; run = out / name
                values = dict(template, seed=seed, out=str(run), height=height,
                    obstacle_width=width, obstacle_spec=str(scene), step_route=route)
                arguments = out / f'{name}_arguments.json'; arguments.write_text(json.dumps(values, indent=2) + '\n')
                cases.append(dict(id=name, seed=seed, run=str(run), arguments=str(arguments),
                    method=method, family=family, width=width, height=height,
                    expected_route='cross' if height == .04 else 'bypass',
                    split=('val' if i % 3 == 2 else 'train') if args.stage == 'collect' else 'test'))
    sources = list(ROOT.glob('simulation/bruce_*.py')) + list((ROOT / 'control').glob('*.py'))
    sources += list(out.glob('*_scene.json')) + list(out.glob('*_arguments.json'))
    sources += [template_path, Path(template['initial_native_angles'])]
    if args.models: sources += list(args.models.glob('*/last.pt')) + [args.models / 'protocol.json']
    hashes = {str(p): digest(p) for p in sources}
    protocol = dict(cases=cases, stage=args.stage, frozen_sha256=hashes,
        candidate_family='common_start_captured_skills_v1', schema='common_start_capture_feedback24_v12',
        learned_route_selection=False, route_policy='Shared observed-height rule',
        actual_model_use='Repeated lateral capture-margin and initial/trailing forward capture decisions',
        held_shape_scope='Historically explored shapes excluded from new matched executor development/fitting',
        no_success_filter=True, all_branches_share_seed_partition=True,
        common_initial_stance=True, original_physical_guards_unchanged=True,
        no_external_support=True, PPO=False, hardware=False, whole_project_complete=False)
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    for p in sources:
        if p.suffix == '.py':
            target = out / 'source_snapshot' / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(p.read_bytes())
    def one(case):
        cmd = ['python3', str(ROOT / 'simulation/bruce_gpu_exec.py'), PYTHON,
            str(ROOT / 'simulation/bruce_common_capture_model_sim.py'), '--arguments', case['arguments'],
            '--out', case['run'], '--method', case['method']]
        if args.models: cmd += ['--models', str(args.models.resolve())]
        with (out / f"{case['id']}.log").open('x') as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
        path = Path(case['run']) / 'result.json'
        result = relocate_recorded_paths(json.loads(path.read_text())) if path.exists() else {}
        row = dict(case, returncode=rc, result_present=path.exists(),
            success=result.get('success', False), outcome=result.get('outcome', 'software_error'))
        (out / f"{case['id']}_status.json").write_text(json.dumps(row, indent=2) + '\n')
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool: rows = list(pool.map(one, cases))
    changed = [p for p, h in hashes.items() if digest(p) != h]
    errors = sum(r['returncode'] != 0 or not r['result_present'] for r in rows)
    summary = dict(results=rows, source_integrity=not changed, changed=changed,
        software_errors=errors, physical_successes=sum(r['success'] and r['returncode'] == 0 for r in rows),
        physical_failures=sum(not r['success'] and r['returncode'] == 0 for r in rows))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('results', 'changed')}), flush=True)
    if changed or errors: raise RuntimeError('Source/software failure;retain logs')


if __name__ == '__main__': main()
