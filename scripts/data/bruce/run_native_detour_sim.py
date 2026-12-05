"""Offline adapter for native walking detour; never accesses robot devices."""
import argparse,json,sys,hashlib,shutil,os
from pathlib import Path
from types import SimpleNamespace
import native_crossing_tasks
from native_detour_tasks import NativeDetourTasks
import run_native_reference_sim as runner


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arguments',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--engine',choices=('genesis','mujoco'),default='mujoco')
    p.add_argument('--wbc',choices=('native','urdf'),default='native')
    p.add_argument('--task-mode',choices=('native','quasistatic','preview','pure_dcm','diagonal'),default='native')
    a=p.parse_args();values=json.loads(a.arguments.read_text());values.update(out=str(a.out),strategy='cross',physics_engine=a.engine,duration=values.get('duration',36.),
        hjepa_checkpoint=None,hjepa_experiment=None)
    for k in ('out','repo','fixture','sole_geometry','initial_native_angles','obstacle_spec','imu_replay','hjepa_checkpoint','hjepa_experiment','hjepa_proposal'):
        if values.get(k) is not None:values[k]=Path(values[k])
    # Dependency injection is confined to this private process, never to the
    # source repository or a live memory manager.
    if a.task_mode in ('quasistatic','preview'):
        from multistrategy_tasks import BypassTasks
        native_crossing_tasks.NativeCrossingTasks=BypassTasks
        if a.task_mode=='quasistatic':
            values.update(planner='quasistatic',middle=values.get('quasi_middle_s',.9),swing=.8,transfer=values.get('quasi_transfer_s',1.2),crouch=.01,clearance=.055,
                dcm_landing=False,capture=0.,early_second_capture=False,terminal_controller='polynomial',
                tracking_law='legacy',strategy='cross')
    elif a.task_mode=='pure_dcm':
        from pure_dcm_detour_tasks import PureDCMDetourTasks
        native_crossing_tasks.NativeCrossingTasks=PureDCMDetourTasks
    elif a.task_mode=='diagonal':
        from diagonal_detour_tasks import DiagonalDetourTasks
        native_crossing_tasks.NativeCrossingTasks=DiagonalDetourTasks
    else:native_crossing_tasks.NativeCrossingTasks=NativeDetourTasks
    if a.wbc=='urdf':
        from urdf_wbc_private import URDFWBCPrivate
        from functools import partial
        runner.NativeWBCPrivate=partial(URDFWBCPrivate,profile=values.get('urdf_control_profile',{}))
    elif values.get('detour_heading_rad',0):
        from turning_native_wbc import TurningNativeWBCPrivate
        runner.NativeWBCPrivate=TurningNativeWBCPrivate
    # Capture source bytes before running, so later edits cannot change the
    # provenance of a simulation that was already started.
    source_paths=[Path(__file__),Path(__file__).with_name('native_detour_tasks.py'),
        values['repo']/'Play/Walking/high_level.py',values['repo']/'Play/Walking/walking_macros.py',
        Path(__file__).with_name('multistrategy_tasks.py'),Path(__file__).with_name('model_based_crossing.py'),
        Path(__file__).with_name('urdf_wbc_private.py'),Path(__file__).with_name('turning_native_wbc.py'),Path(__file__).with_name('pure_dcm_detour_tasks.py'),Path(__file__).with_name('diagonal_detour_tasks.py')]
    source_paths.append(Path(__file__).with_name('bypass_route_audit.py'))
    source_bytes={p:p.read_bytes() for p in source_paths}
    os.environ['BRUCE_AUDIT_DETOUR_ROUTE']='1'
    try:runner.main(SimpleNamespace(**values))
    finally:
        if (a.out/'result.json').exists():
            result=json.loads((a.out/'result.json').read_text());result.pop('effective_preview',None)
            (a.out/'physics_result_before_strategy_audit.json').write_text(json.dumps(result,indent=2)+'\n')
            result['planner']['kind']='upstream native three-step DCM QP + observable detour waypoint feedback'
            result['strategy']=dict(result.get('strategy',{}),type='bypass',implementation='native_detour_tasks.py',finite_crossing_preview_used=False)
            result['low_level']=a.wbc
            result['urdf_control_profile']=values.get('urdf_control_profile',{})
            result['feedback']['contact_measurement_profile']=values.get('sensor_contact_profile','strict3N')
            result['feedback']['contact_profile_hardware_calibrated']=False
            sources=(Path(__file__),Path(__file__).with_name('native_detour_tasks.py'),values['repo']/'Play/Walking/high_level.py',values['repo']/'Play/Walking/walking_macros.py')
            if a.task_mode in ('quasistatic','preview'):
                result['planner']['kind']='quasistatic COM/foot tasks with rolling support' if a.task_mode=='quasistatic' else 'bounded short-step lateral/forward native preview stages'
                result['strategy']['implementation']='multistrategy_tasks.py'
                sources=(Path(__file__),Path(__file__).with_name('multistrategy_tasks.py'),Path(__file__).with_name('model_based_crossing.py'))
            if a.task_mode=='pure_dcm':
                result['planner']['kind']='serializable DCM capture footsteps + measured-contact handoff and terminal balance'
                result['strategy']['implementation']='pure_dcm_detour_tasks.py'
                sources=(Path(__file__),Path(__file__).with_name('pure_dcm_detour_tasks.py'),values['repo']/'Play/Walking/high_level.py')
                if values.get('bypass_native_forward',False):
                    result['strategy']['finite_crossing_preview_used']=True
                    result['planner']['kind']+=' + finite forward previews'
            if a.wbc=='urdf':
                sources=sources+(Path(__file__).with_name('urdf_wbc_private.py'),)
                result['contact_force_audit']=dict(semantics='URDF lower-sole optimization forces; native toe/heel absent-contact statistic does not apply')
                result['controller']='URDF constrained inverse dynamics with native motor command map; '+values['state_source']
            if a.task_mode=='diagonal':
                result['planner']['kind']='depth-edge diagonal bypass with finite two-foot preview'
                result['strategy'].update(implementation='diagonal_detour_tasks.py',finite_crossing_preview_used=True,
                    scope='Narrow off-center obstacles; not centered50cm beams')
                sources=(Path(__file__),Path(__file__).with_name('diagonal_detour_tasks.py'))
            elif values.get('detour_heading_rad',0):sources=sources+(Path(__file__).with_name('turning_native_wbc.py'),)
            sources=sources+(Path(__file__).with_name('bypass_route_audit.py'),)
            audit=result.get('detour_route_audit',{})
            result['crossing_completion_success']=result['success']
            result['strategy']['qualified_bypass']=bool(result['success'] and audit.get('horizontal_detour_verified',False))
            if result['success'] and not result['strategy']['qualified_bypass']:
                result.update(success=False,outcome='detour_route_not_satisfied',trial_complete=False)
            for source in sources:
                result['source_sha256'][str(source)]=hashlib.sha256(source_bytes[source]).hexdigest()
                (a.out/'source_snapshot'/source.name).write_bytes(source_bytes[source])
            (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
