#!/usr/bin/env python3
"""Run a frozen controller over seeded perturbations; count every outcome.

Simulation only. Source edits during a suite stop it, so tuning cannot silently
change the controller under evaluation. A suite's rate is NOT a hardware rate.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main(a):
    script=Path(__file__).with_name('run_model_crossing.py')
    allowed=set()
    for node in ast.walk(ast.parse(script.read_text())):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
            for arg in node.args:
                if isinstance(arg,ast.Constant) and isinstance(arg.value,str) and arg.value.startswith('--'):
                    allowed.add(arg.value[2:].replace('-','_'))
    cfg=json.loads(a.base_config.read_text())
    cfg={k:v for k,v in cfg.items() if k in allowed}
    cfg.update(noise_level=a.noise_level,motor_noise_level=a.motor_noise_level,
               feedback_delay_steps=a.delay_steps,video=a.video,live=False,start_paused=False)
    if a.randomize:cfg['randomize']=True
    if a.overrides:cfg.update(json.loads(a.overrides))
    out=a.out.resolve();out.mkdir(exist_ok=False,parents=True)
    sources=[script.parent/name for name in ('model_based_crossing.py','run_model_crossing.py',
        'bear_force_reference.py','static_load_estimator.py','crossing_core_rpc_client.py','crossing_core_rpc_server.py','five_cm_crossing_core.py','crossing_ik_impedance.py','crossing_split_transfer.py','crossing_standing_preparation.py','measured_crossing_plan.py','reusable_wbc_qp.py','native_imu_orientation.py',
        'crossing_robustness.py','crossing_contact_estimator.py','trajectory_crossing_controller.py','crossing_lqr.py',
        'crossing_anchored_estimator.py','crossing_inertial_estimator.py','crossing_accelerometer.py','bruce_hardware_frames.py','hardware_condition_profile.py','koala_actuator.py','crossing_verified_env.py','rl_crossing_noarm_env.py')]
    hashes={str(p):digest(p) for p in sources}
    report=dict(domain='simulation',hardware_io=False,hardware_qualified=False,
        probability_scope='Empirical rate under listed assumed simulator perturbations only',
        base_config=cfg,source_hashes=hashes,seeds=a.seeds,results=[],started_unix=time.time())
    def save(status):
        report.update(status=status,completed=len(report['results']),
            successes=sum(r['strict_success'] for r in report['results']))
        report['success_rate']=report['successes']/report['completed'] if report['completed'] else None
        temp=out/'summary.partial';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2))
        temp.replace(out/'summary.json')
    save('running')
    env=None
    jobs=([dict(seed=seed,name=f'seed_{seed}',overrides={}) for seed in a.seeds]
          if a.cases is None else json.loads(a.cases.read_text()))
    try:
        for job in jobs:
            seed=job['seed'];name=job['name']
            if any(digest(Path(p))!=h for p,h in hashes.items()):
                raise RuntimeError('Controller source changed during evaluation; use a new suite')
            values={**cfg,**job.get('overrides',{}),'seed':seed,'out':str(out/name)}
            cmd=[sys.executable,str(script)]
            for k,v in values.items():
                if k not in allowed or v is None or v is False:continue
                cmd.append('--'+k.replace('_','-'))
                if v is not True:cmd.append(str(v))
            report['current_seed']=seed;report['current_case']=name;save('running')
            if a.fresh_process:
                with (out/f'{name}.log').open('w') as log:
                    proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
                code=proc.returncode
            else:
                import run_model_crossing as runner
                args=runner.build_parser().parse_args(cmd[2:])
                try:
                    env=runner.main(args,reuse_env=env);code=0
                except Exception as exc:
                    env=getattr(runner,'LAST_ENV',env);code=1
                    failure=dict(strict_success=False,reason=repr(exc),
                        failure_stage='setup_before_control_or_runner_error',hardware_qualified=False)
                    Path(values['out']).mkdir(parents=True,exist_ok=True)
                    (Path(values['out'])/'result.json').write_text(json.dumps(failure,indent=2)+'\n')
            result_path=Path(values['out'])/'result.json'
            result=json.loads(result_path.read_text()) if result_path.exists() else dict(
                strict_success=False,reason=f'process_exit_{code}_without_result')
            report['results'].append(dict(seed=seed,case=name,run=values['out'],**result))
            save('running')
            print(json.dumps(dict(seed=seed,case=name,strict_success=result['strict_success'],reason=result['reason'],
                completed=report['completed'],successes=report['successes']),ensure_ascii=False),flush=True)
    except BaseException as exc:
        report['error']=repr(exc);save('interrupted');raise
    save('completed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--noise-level',type=float,default=1.)
    p.add_argument('--motor-noise-level',type=float,default=None)
    p.add_argument('--delay-steps',type=int,default=1)
    p.add_argument('--randomize',action='store_true')
    p.add_argument('--video',action='store_true')
    p.add_argument('--fresh-process',action='store_true',help='Rebuild physics in a separate process for every seed')
    p.add_argument('--cases',type=Path,help='JSON list of named cases with seed and argument overrides')
    p.add_argument('--overrides',help='JSON object of run_model_crossing argument overrides')
    main(p.parse_args())
