"""Build a factual dataset/study inventory; never mark unfinished goals complete."""
from pathlib import Path
import json,datetime
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    datasets=[];unique={}
    for name in ['native_crossing_feedback_39','native_mujoco_expert_36','native_mujoco_expert_168','factorial_shape_test_135',
                 'evaluation_fresh_shapes_225','evaluation_fresh_runtime_30','native_multistrategy_206','evaluation_typed_joint_40','evaluation_effort_only_8','evaluation_late_profiles_33',
                 'evaluation_late_counterfactual_16','late_outcome_calibration_24','late_outcome_test_16','evaluation_late_outcome_live_2',
                 'evaluation_landing_development_2','evaluation_landing_mpc_32','evaluation_landing_choice_ablation_8',
                 'evaluation_crossing_clearance_development_2','evaluation_skill_block_shape_exploration_24',
                 'evaluation_skill_block_counterfactual_2','evaluation_canonical_skill_ablation_8',
                 'evaluation_route_geometry_fresh_8','evaluation_terminal_capture_ablation_4',
                 'current_controller_box_60',
                 'evaluation_observed_contact_terminal_development_v1',
                 'evaluation_support_relative_development_v1',
                 'evaluation_support_relative_paired_development_v1',
                 'evaluation_support_relative_confirmation_v1',
                 'evaluation_support_relative_height_handoff_v1',
                 'evaluation_support_relative_handoff_confirmation_v1']:
        card=T/f'dataset/{name}.json';data=card.with_suffix('.h5')
        if not card.exists() or not data.exists():continue
        m=json.loads(card.read_text());sources=m['episode_sources']
        for source in sources:
            key=source['run'];old=unique.get(key)
            if old is not None and old['success']!=source['success']:raise ValueError('Conflicting repeated source label')
            unique[key]=source
        datasets.append(dict(path=str(data),sha256=m['sha256'],episodes=m['episodes'],frames=m['frames'],
            successes=m['success_episodes'],failures=m['failure_episodes'],
            partition=m.get('partition','fitting_and_legacy_archive; see grouped data_audit.json'),
            strategies=sorted({s.get('strategy',{}).get('type','cross') for s in sources}),
            engines=sorted({s.get('physics_engine','genesis') for s in sources}),
            independent_parent_groups='See per-experiment grouped data audit; paired branches are not independent trials'))
    studies=[]
    for name in ['held_out_shape_v1','held_out_shape_v2','mujoco_4cm_sensor','mujoco_option_heldout','option_no_hierarchy',
                 'option_no_outcome','option_adaptive_monitor','option_fast_proposal','mujoco_long_options',
                 'parameter_sensitivity','factorial_shape_robustness','long_trained_subgoals',
                 'fresh_shape_frozen_expanded','fresh_shape_runtime_ablation','fresh_runtime_comparison']:
        p=T/name/'statistics.json'
        if not p.exists():continue
        r=json.loads(p.read_text());studies.append(dict(name=name,path=str(p),episodes=r['episode_count'],
            physical_conditions=r.get('physical_condition_count',r['independent_physical_conditions']),
            methods=r['methods'],same_prefix_verified=r['prefix_all_passed'],zero_root_force=r['all_base_forces_zero'],
            role='Historical/development or ablation; see predeclared protocol. Previously evaluated shape families are not untouched tests.'))
    audit=[]
    for experiment in ['adapted_experiment','mujoco_hierarchy','expanded_hierarchy','multistrategy_hierarchy']:
        path=T/f'models/{experiment}/data_audit.json'
        if not path.exists():continue
        r=json.loads(path.read_text());splits={}
        for split,info in r['splits'].items():
            groups={r['episode_groups'][str(i)] for i in info['episodes']}
            hashes=set(info['trajectory_hashes']);splits[split]=(groups,hashes)
        for i,(a,(ga,ha)) in enumerate(splits.items()):
            for b,(gb,hb) in list(splits.items())[i+1:]:
                if ga&gb or ha&hb:raise ValueError('Leakage across declared group splits')
        audit.append(dict(experiment=experiment,declared_parent_groups_disjoint=True,full_trajectory_hashes_disjoint=True,
            splits={k:dict(episodes=len(r['splits'][k]['episodes']),groups=len(v[0]),
                successes=r['splits'][k]['successes'],failures=r['splits'][k]['failures']) for k,v in splits.items()},
            legacy_test_inspected=experiment=='adapted_experiment'))
    videos=[]
    # Index independent formal executions, retaining both labels, not only demonstrations.
    for name in ['factorial_shape_robustness','fresh_shape_frozen_expanded','fresh_shape_runtime_ablation']:
        manifest=T/name/'manifest.json'
        if not manifest.exists():continue
        for c in json.loads(manifest.read_text())['cases']:
            path=Path(c['settings']['out']);p=path/'result.json'
            if not p.exists():continue
            r=json.loads(p.read_text())
            if r['outcome'] in ('software_error','interrupted'):continue
            videos.append(dict(suite=name,family=c['family'],height_m=c['height'],seed=c['seed'],
                method=c['method'],success=r['success'],outcome=r['outcome'],video=str(path/'execution.mp4'),trace=str(path/'trace.npz')))
    bypass_runs=[]
    for path in [T/'bypass_route_release_height',T/'typed_early_bypass_smoke']:
        result=path/'result.json'
        if result.exists():
            r=json.loads(result.read_text())
            if r.get('success') and r.get('strategy',{}).get('qualified_bypass'):
                bypass_runs.append(dict(run=str(path),video=str(path/'execution.mp4'),scope=r['strategy'].get('scope','Narrow off-center obstacle; controlled fixture')))
    for name in ('multistrategy_experts_v1','typed_multistrategy_frozen_v1','late_v4_validation'):
        summary=T/name/'summary.json'
        if not summary.exists():continue
        for c in json.loads(summary.read_text())['results']:
            if not c.get('run'):continue
            path=Path(c['run']);r=json.loads((path/'result.json').read_text())
            videos.append(dict(suite=name,family=c['family'],height_m=c.get('height',r['obstacle'].get('height_z_m')),seed=c['seed'],
                method=c.get('method') or r.get('strategy',{}).get('selector',c.get('strategy')),success=r['success'],outcome=r['outcome'],video=str(path/'execution.mp4'),trace=str(path/'trace.npz')))
            if name=='late_v4_validation' and r['success'] and r.get('strategy',{}).get('qualified_bypass'):
                bypass_runs.append(dict(run=str(path),video=str(path/'execution.mp4'),scope='4cm high narrow off-center obstacle; see recorded dimensions'))
    for directory in (T/'late_counterfactual_bank_v1',T/'late_outcome_frozen_v1/calibration',T/'late_outcome_frozen_v1/test',T/'late_outcome_live_v1',
                      T/'landing_mpc_development_v1',T/'landing_mpc_frozen_v1',T/'landing_choice_only_ablation_v1',
                      T/'crossing_clearance_development_v1',T/'skill_block_shape_exploration_v1',
                      T/'skill_block_shape_counterfactual_v1',T/'canonical_skill_shape_ablation_v1',
                      T/'route_geometry_fresh_v1',T/'terminal_capture_ablation_v1',
                      T/'current_controller_coverage_v1',
                      T/'observed_contact_terminal_development_v1',
                      T/'support_relative_development_v1',
                      T/'support_relative_paired_development_v1',
                      T/'support_relative_confirmation_v1',
                      T/'support_relative_height_handoff_v1',
                      T/'support_relative_handoff_confirmation_v1'):
        summary=directory/'summary.json'
        if not summary.exists():summary=directory/'statistics.json'
        if not summary.exists():continue
        for c in json.loads(summary.read_text())['results']:
            path=Path(c['run']);result=path/'result.json'
            if not result.exists():continue
            r=json.loads(result.read_text())
            if r['outcome'] in ('software_error','interrupted'):continue
            videos.append(dict(suite=str(directory.relative_to(T)),family=c.get('family',r['obstacle'].get('family','unknown')),height_m=c.get('height',r['obstacle']['height_z_m']),seed=c.get('seed',r['arguments']['seed']),
                method=c.get('method',c.get('strategy')),success=r['success'],outcome=r['outcome'],video=str(path/'execution.mp4'),trace=str(path/'trace.npz')))
            if r['success'] and r.get('strategy',{}).get('qualified_bypass'):
                bypass_runs.append(dict(run=str(path),video=str(path/'execution.mp4'),scope='New bounded counterfactual/readout evaluation; exact dimensions and role in source protocol'))
    report=dict(updated_at=datetime.datetime.now().astimezone().isoformat(),overall_complete=False,PPO_used=False,hardware_deployment_qualified=False,
        current_scope_excluded=['PPO training','Hardware connection,control,deployment and calibration'],
        datasets=datasets,unique_exported_physical_runs=len(unique),unique_success_runs=sum(s['success'] for s in unique.values()),
        unique_failure_runs=sum(not s['success'] for s in unique.values()),
        schemas=dict(raw_proprio=32,prepared_proprio=35,raw_motor_action=300,model_task_action=130,
            skill_macro_action=15,skill_macro_forecast_horizon_s=2.,
            physics_record_hz=50,low_level_hz=500,RGB='External static simulation camera 224x224; model64x64',
            truth_diagnostics='qpos/next_qpos/physics; excluded from causal controller/model observations',
            success='Both full soles beyond far face +5mm, body beyond far +3cm, no collision/base support,3sec continuous stable hold',
            action_semantics='10 task commands per20ms; WBC recomputes motor requests from measured state, no open-loop angle replay'),
        qualified_bypass_examples=bypass_runs,split_audit=audit,studies=studies,unresolved=['Bypass robustness and centered wide-obstacle lateral locomotion remain limited','Combined typed multi-strategy evaluation' if not (T/'typed_multistrategy_frozen_v1/summary.json').exists() else 'See typed joint evaluation: completing trials does not establish superiority',
            'No statistically established H-JEPA superiority; parameter sensitivity exposed severe failures'],
        source_taskbook=str(Path('/home/user/桌面/毕业设计任务书-洪竞权.docx')))
    (T/'research_inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (T/'evaluation_video_index.json').write_text(json.dumps(videos,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['unique_exported_physical_runs','unique_success_runs','unique_failure_runs','overall_complete']},indent=2))


if __name__=='__main__':main()
