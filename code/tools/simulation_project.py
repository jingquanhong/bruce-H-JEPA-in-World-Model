"""Small navigation/launch entry. Existing frozen research sources stay intact."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from layout_runtime import project_roots, archive_run_logs, result_relative

ROOT = Path(__file__).resolve().parents[1]
P = ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'
MODELS = ROOT.parent/'models/bruce_hjepa_finish_20261206/common_capture_worldmodels_v1'
MACRO_MODELS = ROOT.parent/'models/bruce_hjepa_finish_20261206/macro_route_worldmodels_v1'
MACRO_ENVELOPE = ROOT.parent/'models/bruce_hjepa_finish_20261206/macro_route_envelope_v2'
REPORT = P/'reliability64_report_v1/report.json'
from project_paths import relocate


def read(path):
    return relocate_recorded_paths(json.loads(path.read_text()))


def storage_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (ROOT.parent if path.parts[0] in ('results', 'data', 'models', 'logs') else ROOT)/path
    return path.resolve()


def output_path(value, name):
    result = storage_path(value or Path('results/runs')/(
        name + '_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    if not result.is_relative_to(ROOT.parent/'results'):
        raise ValueError('Output must be a new directory under results/')
    if result.exists():
        raise FileExistsError(f'Use a new output directory: {result}')
    return result


def launch(script, options, dry_run=False):
    command = [sys.executable, str(ROOT/'simulation/bruce_gpu_exec.py'), sys.executable,
               str(ROOT/'simulation'/script), *map(str, options)]
    print(json.dumps({'command': command, 'cwd': str(ROOT),
                      'PPO': False, 'hardware': False}, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        return 0
    env = dict(os.environ, BRUCE_PYTHON=sys.executable, PYTHONHASHSEED='0',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    output = Path(options[options.index('--out')+1]).resolve() if '--out' in options else None
    _, data_root, log_root = project_roots()
    name = result_relative(output) if output else Path(script.removesuffix('.py'))
    log = log_root/'terminal'/name/'stdout.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    print('Terminal log: ' + str(log), flush=True)
    with log.open('x') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                stream.write(line); stream.flush()
                print(line, end='', flush=True)
            returncode = process.wait()
        finally:
            if output is not None:
                archive_run_logs(output)
    return returncode


def doctor():
    checks = {f'dependency:{name}': importlib.util.find_spec(name) is not None
              for name in ['torch', 'mujoco', 'numpy', 'h5py', 'scipy', 'osqp', 'cv2', 'matplotlib']}
    checks['comparison_report'] = REPORT.is_file()
    checks['models_protocol'] = (MODELS/'protocol.json').is_file()
    for architecture, level in [('hierarchy', 3), ('flat', 1)]:
        checks[f'parent:{architecture}'] = (ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'/
            f'physical_hierarchy_worldmodels_v2/{architecture}/l{level}_seed42/last.pt').is_file()
        for seed in [42, 43, 44]:
            checks[f'readout:{architecture}:{seed}'] = (MODELS/f'mixed_{architecture}_s{seed}/last.pt').is_file()
    if checks['models_protocol']:
        for collection in relocate(read(MODELS/'protocol.json')['collections']):
            folder = Path(collection)
            checks['collection:' + folder.name] = (folder/'protocol.json').is_file() and (folder/'summary.json').is_file()
    print(json.dumps({'python': sys.executable, 'root': str(ROOT), 'checks': checks,
                      'passed': all(checks.values()),
                      'scope': 'Dependency and artifact presence;not a physical success test'}, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action')
    commands.add_parser('doctor', help='Check environment/model/data availability without motor or simulation commands')
    commands.add_parser('status', help='Show existing results;does not restart interrupted batches')
    demo = commands.add_parser('demo', help='Replay a previously successful paired comparison condition')
    demo.add_argument('--route', choices=['cross', 'bypass'], default='cross')
    demo.add_argument('--method', choices=['hierarchy', 'flat', 'rule'], default='hierarchy')
    demo.add_argument('--models', type=Path, default=MODELS)
    demo.add_argument('--out', type=Path)
    demo.add_argument('--dry-run', action='store_true')
    train = commands.add_parser('train', help='Refit common-start readouts using saved train/validation collections')
    train.add_argument('--updates', type=int, default=600)
    train.add_argument('--out', type=Path)
    train.add_argument('--dry-run', action='store_true')
    auto = commands.add_parser('autonomous', help='End-to-end autonomous macro route + micro step H-JEPA (Method B)')
    auto.add_argument('--scenario', choices=['low', 'high'], default='low')
    auto.add_argument('--method', choices=['hierarchy', 'flat', 'rule'], default='hierarchy')
    auto.add_argument('--models', type=Path, default=MODELS)
    auto.add_argument('--route-models', type=Path, default=MACRO_MODELS)
    auto.add_argument('--route-envelope', type=Path, default=MACRO_ENVELOPE)
    auto.add_argument('--bypass-time-cost', type=float, default=3.5)
    auto.add_argument('--out', type=Path)
    auto.add_argument('--dry-run', action='store_true')
    bench = commands.add_parser('autonomous-bench', help='Paired 96-run end-to-end autonomous benchmark (Method B)')
    bench.add_argument('--n-per-route', type=int, default=16)
    bench.add_argument('--workers', type=int, default=2)
    bench.add_argument('--bypass-time-cost', type=float, default=3.5)
    bench.add_argument('--models', type=Path, default=MODELS)
    bench.add_argument('--route-models', type=Path, default=MACRO_MODELS)
    bench.add_argument('--route-envelope', type=Path, default=MACRO_ENVELOPE)
    bench.add_argument('--out', type=Path)
    bench.add_argument('--dry-run', action='store_true')
    zs = commands.add_parser('zeroshot', help='Zero-shot OOD generalization benchmark across unseen scenarios (Method A)')
    zs.add_argument('--suite', choices=['quick10', 'paired192'], default='paired192')
    zs.add_argument('--seeds-per-scenario', type=int, default=8)
    zs.add_argument('--scenarios', nargs='+')
    zs.add_argument('--methods', nargs='+', choices=['hierarchy', 'flat', 'rule'], default=['hierarchy', 'flat', 'rule'])
    zs.add_argument('--workers', type=int, default=2)
    zs.add_argument('--bypass-time-cost', type=float, default=3.5)
    zs.add_argument('--models', type=Path, default=MODELS)
    zs.add_argument('--route-models', type=Path, default=MACRO_MODELS)
    zs.add_argument('--route-envelope', type=Path, default=MACRO_ENVELOPE)
    zs.add_argument('--out', type=Path)
    zs.add_argument('--dry-run', action='store_true')
    stress = commands.add_parser('stress-bench', help='Paired multi-step bypass stress-test benchmark with McNemar tests')
    stress.add_argument('--n-noise', type=int, default=16)
    stress.add_argument('--n-push', type=int, default=8)
    stress.add_argument('--workers', type=int, default=2)
    stress.add_argument('--bypass-time-cost', type=float, default=3.5)
    stress.add_argument('--models', type=Path, default=MODELS)
    stress.add_argument('--route-models', type=Path, default=MACRO_MODELS)
    stress.add_argument('--route-envelope', type=Path, default=MACRO_ENVELOPE)
    stress.add_argument('--out', type=Path)
    stress.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.action is None:
        parser.print_help()
        return 0
    if args.action == 'doctor':
        return doctor()
    if args.action == 'status':
        report = read(REPORT)
        print(json.dumps({'paired192': report['pooled64'],
            'event_path_latest': read(P/'event_path_study_v1/status.json'),
            'saved_pid_is_not_a_liveness_check': True}, ensure_ascii=False, indent=2))
        return 0
    if args.action == 'demo':
        rows = read(REPORT)['cumulative_results']
        # Choose geometry/seed once from an H success; all three methods get
        # the identical condition, even when another method failed there.
        row = next(r for r in rows if r['method'] == 'hierarchy' and r['success'] and r['route'] == args.route)
        original = Path(relocate(row['arguments']))
        payload = relocate(read(original))
        result = output_path(args.out, args.method + '_' + args.route)
        scenario = result.parent/(result.name + '_arguments.json')
        if scenario.exists():
            raise FileExistsError(scenario)
        payload['out'] = str(result)
        if not args.dry_run:
            result.parent.mkdir(parents=True, exist_ok=True)
            scenario.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'reference_id': row['id'], 'route': args.route,
                          'same_condition_replay_not_new_independent_sample': True,
                          'original_arguments': str(original),
                          'dry_run_writes_no_files': args.dry_run}, ensure_ascii=False, indent=2), flush=True)
        return launch('bruce_common_capture_model_sim.py', [
            '--arguments', scenario, '--out', result,
            '--method', args.method, '--models', storage_path(args.models)], args.dry_run)
    if args.action == 'train':
        if args.updates <= 0:
            parser.error('--updates must be positive')
        collections = relocate(read(MODELS/'protocol.json')['collections'])
        result = output_path(args.out, 'common_models')
        return launch('bruce_common_capture_worldmodel.py', [
            '--collection', *collections, '--updates', args.updates,
            '--seeds', 42, 43, 44, '--out', result], args.dry_run)
    if args.action == 'autonomous':
        base_route = 'cross' if args.scenario == 'low' else 'bypass'
        rows = read(REPORT)['cumulative_results']
        row = next(r for r in rows if r['method'] == 'hierarchy' and r['success'] and r['route'] == base_route)
        original = Path(relocate(row['arguments']))
        payload = relocate(read(original))
        result = output_path(args.out, f'autonomous_{args.scenario}_{args.method}')
        scenario = result.parent/(result.name + '_arguments.json')
        if scenario.exists():
            raise FileExistsError(scenario)
        payload['out'] = str(result)
        payload['step_route'] = 'auto'
        if not args.dry_run:
            result.parent.mkdir(parents=True, exist_ok=True)
            scenario.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'scenario': args.scenario, 'method': args.method,
                          'end_to_end_autonomous_route': True,
                          'original_arguments': str(original),
                          'dry_run_writes_no_files': args.dry_run}, ensure_ascii=False, indent=2), flush=True)
        return launch('bruce_autonomous_hjepa_sim.py', [
            '--arguments', scenario, '--out', result, '--method', args.method,
            '--models', storage_path(args.models),
            '--route-models', storage_path(args.route_models),
            '--route-envelope', storage_path(args.route_envelope),
            '--bypass-time-cost', args.bypass_time_cost], args.dry_run)
    if args.action == 'autonomous-bench':
        result = output_path(args.out, 'autonomous_bench96')
        cmd = [sys.executable, str(ROOT/'simulation/bruce_autonomous_benchmark96.py'),
               '--out', str(result),
               '--n-per-route', str(args.n_per_route),
               '--workers', str(args.workers),
               '--bypass-time-cost', str(args.bypass_time_cost),
               '--models', str(storage_path(args.models)),
               '--route-models', str(storage_path(args.route_models)),
               '--route-envelope', str(storage_path(args.route_envelope))]
        print(json.dumps({'command': cmd, 'cwd': str(ROOT)}, ensure_ascii=False, indent=2), flush=True)
        if args.dry_run:
            return 0
        env = dict(os.environ, BRUCE_PYTHON=sys.executable, PYTHONHASHSEED='0',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        return subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if args.action == 'zeroshot':
        result = output_path(args.out, 'zeroshot_ood')
        options = ['--out', str(result), '--suite', args.suite,
                   '--seeds-per-scenario', str(args.seeds_per_scenario),
                   '--methods', *args.methods,
                   '--workers', str(args.workers),
                   '--bypass-time-cost', str(args.bypass_time_cost),
                   '--models', str(storage_path(args.models)),
                   '--route-models', str(storage_path(args.route_models)),
                   '--route-envelope', str(storage_path(args.route_envelope))]
        if args.scenarios:
            options.extend(['--scenarios', *args.scenarios])
        cmd = [sys.executable, str(ROOT/'simulation/bruce_zeroshot_benchmark.py'), *options]
        print(json.dumps({'command': cmd, 'cwd': str(ROOT)}, ensure_ascii=False, indent=2), flush=True)
        if args.dry_run:
            return 0
        env = dict(os.environ, BRUCE_PYTHON=sys.executable, PYTHONHASHSEED='0',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        return subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if args.action == 'stress-bench':
        result = output_path(args.out, 'stress_bench')
        cmd = [sys.executable, str(ROOT/'simulation/bruce_stress_benchmark.py'),
               '--out', str(result),
               '--n-noise', str(args.n_noise),
               '--n-push', str(args.n_push),
               '--workers', str(args.workers),
               '--bypass-time-cost', str(args.bypass_time_cost),
               '--models', str(storage_path(args.models)),
               '--route-models', str(storage_path(args.route_models)),
               '--route-envelope', str(storage_path(args.route_envelope))]
        print(json.dumps({'command': cmd, 'cwd': str(ROOT)}, ensure_ascii=False, indent=2), flush=True)
        if args.dry_run:
            return 0
        env = dict(os.environ, BRUCE_PYTHON=sys.executable, PYTHONHASHSEED='0',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        return subprocess.run(cmd, cwd=ROOT, env=env).returncode
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
