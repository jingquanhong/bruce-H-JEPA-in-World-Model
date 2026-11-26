#!/usr/bin/env python3
"""Export an experimental CPU policy package; never connect to robot hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn


def main(args):
    torch.set_num_threads(1)
    data=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=data['config']
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    state={k.removeprefix('actor.'):v for k,v in data['model'].items() if k.startswith('actor.')}
    actor=nn.Sequential(nn.Linear(state['0.weight'].shape[1],state['0.weight'].shape[0]),nn.ELU(),
                        nn.Linear(state['2.weight'].shape[1],state['2.weight'].shape[0]),nn.ELU(),
                        nn.Linear(state['4.weight'].shape[1],state['4.weight'].shape[0])).eval()
    actor.load_state_dict(state)
    scripted=torch.jit.script(actor)
    scripted.save(str(out/'actor_cpu.ts'))
    arrays={}
    for i,k in enumerate(('0','2','4')):
        arrays[f'weight_{i}']=state[f'{k}.weight'].numpy()
        arrays[f'bias_{i}']=state[f'{k}.bias'].numpy()
    np.savez(out/'actor_numpy.npz',**arrays)
    from policy_numpy import NumpyPolicy
    numpy_policy=NumpyPolicy(out/'actor_numpy.npz')
    inputs=torch.randn(100,data['obs_dim'])
    with torch.no_grad():
        expected=actor(inputs);actual=scripted(inputs)
        assert torch.isfinite(actual).all()
        assert torch.allclose(actual,expected,atol=1e-6)
        numpy_output=numpy_policy(inputs.numpy())
        assert np.allclose(numpy_output,expected.numpy(),atol=2e-5)
        sample=inputs[:1]
        for _ in range(30):scripted(sample)
        timings=[]
        for _ in range(300):
            start=time.perf_counter();scripted(sample);timings.append((time.perf_counter()-start)*1000)
    run=args.checkpoint.resolve().parent
    copied=[]
    for name in ['guided_reference.npz','actuator_profile.json','controller.json','config.json','reference_validation.json']:
        source=run/name
        if source.exists():shutil.copy2(source,out/name);copied.append(name)
    here=Path(__file__).parent
    for name in ['koala_actuator.py','qualification.py','policy_numpy.py']:
        shutil.copy2(here/name,out/name)
    schema=[('base_quaternion_wxyz',4),('base_height_m',1),('local_base_velocity_m_s',3),
            ('local_base_angular_velocity_scaled_0_25',3),('joint_positions_minus_nominal_rad',10),
            ('joint_velocities_scaled_0_1',10),('feet_minus_base_positions_m',6),
            ('world_foot_velocities_scaled_0_5',6),('two_foot_contacts',2),
            ('relative_obstacle_goal_m',3),('filtered_action_history',10),('gait_sine_cosine',2)]
    if cfg.get('waypoints'):schema += [('scaled_foot_reference_errors',6),('scaled_base_reference_errors',3),('phase_one_hot',7)]
    if cfg.get('com_guidance'):schema += [('COM_reference_error_scaled_5',3),('COM_velocity_scaled_0_5',3)]
    if cfg.get('autoregressive_rho',0):schema += [('previous_raw_action',10)]
    if cfg.get('guided_reference'):schema += [('phase_progress',1)]
    fields=[];offset=0
    for name,count in schema:
        fields.append({'name':name,'offset':offset,'length':count});offset+=count
    assert offset==data['obs_dim'],(offset,data['obs_dim'])
    (out/'observation_schema.json').write_text(json.dumps(fields,ensure_ascii=False,indent=2)+'\n')
    manifest={'policy_status':'experimental_not_hardware_qualified',
              'task_dimensions_m':{'width':.5,'thickness':cfg['thickness'],'height':cfg['height']},
              'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'checkpoint_iteration':data['iteration'],'observation_dimension':data['obs_dim'],
              'action_dimension':10,'inference_cpu_p95_ms_this_host':float(np.percentile(timings,95)),
              'inference_cpu_max_difference':float((actual-expected).abs().max()),
              'numpy_inference_max_difference':float(np.abs(numpy_output-expected.numpy()).max()),
              'strict_training_successes':data.get('screen_successes',0),
              'independent_evaluation_successes':data.get('independent_eval_successes'),
              'control_pipeline':['50 Hz residual policy','retimed joint reference plus filtered residual',
                                  'motor reference speed/angle governor','200 Hz joint PD plus feedforward',
                                  'motor torque-speed/burst operating limits'],
              'required_hardware_integration':['BRUCE state-estimator adapter for observation_schema.json',
                                               'calibrated joint zeros and matching leg linkage',
                                               'phase and support-contact controller with the recorded reference',
                                               'existing low-level command and stop interfaces'],
              'hardware_commands_executed':False,
              'scope':'Offline package. Simulation screens and CPU timing do not qualify hardware deployment.',
              'files':copied+['actor_cpu.ts','actor_numpy.npz','policy_numpy.py','observation_schema.json','koala_actuator.py','qualification.py']}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
