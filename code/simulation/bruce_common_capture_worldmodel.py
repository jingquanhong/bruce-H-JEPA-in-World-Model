"""Causal training windows for a known parameterized feedback skill.

The original predictor, losses, frozen encoders and optimizer are reused.
Only audited fixed-parameter expert feedback stops being an unknown decision.
No future feedback commands or outcome labels are supplied to the predictor.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import bruce_step_worldmodel as w
from bruce_step_worldmodel import (TIMES,STATE_FIELDS,load_parent,encode,localize,
                                  target_indices,auxiliary_data,sha)
from bruce_common_capture_skill_data import (CONTRACT,FAMILY,SCHEMA,
                                      semantic_boundaries,next_unknown_clock,normalize_actions)
ACTION_FIELDS=list(w.ACTION_FIELDS)
ACTION_FIELDS[22]='executor_profile_id_legacy1_compact_cross2_common_capture9'
ACTION_FIELDS[13]='known_forward_capture_option_initial_or_observed_margin_remaining'

def prepare(out,collections):
    cases=[]
    for collection in collections:
        protocol=relocate_recorded_paths(json.loads((collection/'protocol.json').read_text()))
        summary=relocate_recorded_paths(json.loads((collection/'summary.json').read_text()))
        if summary['software_errors'] or not summary['source_integrity']:
            raise ValueError('Collection must be complete and source-consistent')
        cases.extend(protocol['cases'])
    train_seeds={c['seed'] for c in cases if c['split']=='train'}
    val_seeds={c['seed'] for c in cases if c['split']=='val'}
    if train_seeds & val_seeds:raise ValueError('Seed group leaked between train and validation')
    metadata={};audit=[]
    for architecture in ('hierarchy','flat'):
        parent,artifact,device,metadata[architecture]=load_parent(architecture)
        records={split:{level:[] for level in TIMES} for split in ('train','val')}
        for case in cases:
            run=Path(case['run']);split=case['split'];data=np.load(run/'step_observations.npz')
            # Frozen encoding is a target/context transform. No temporal
            # attention sees observations outside each individual frame here.
            latent={level:[] for level in TIMES}
            for start in range(0,len(data['clock']),128):
                values=encode(parent,artifact,device,data['pixels'][start:start+128],
                              data['proprio'][start:start+128],architecture)
                for level in TIMES:latent[level].append(values[level].cpu())
            latent={level:torch.cat(chunks) for level,chunks in latent.items()}
            arguments=relocate_recorded_paths(json.loads(Path(case['arguments']).read_text()))
            events=[json.loads(line) for line in (run/'step_decisions.jsonl').read_text().splitlines()]
            audit.append(dict(seed=case['seed'],split=split,run=str(run),steps=len(events),
                success=bool(relocate_recorded_paths(json.loads((run/'result.json').read_text()))['success']),
                outcome_labels_not_training_inputs=True,
                file_sha256={name:sha(run/name) for name in ('step_observations.npz','step_decisions.jsonl','result.json')}))
            event_actions=[normalize_actions(np.load(run/f'step_decision_{i:03d}.npz')['actions'],e,arguments)[e['selected']] for i,e in enumerate(events)]
            boundaries=semantic_boundaries(events,event_actions,relocate_recorded_paths(json.loads((run/'result.json').read_text())))
            audit[-1]['audited_known_feedback_events']=sum(not value for value in boundaries)
            for index,event in enumerate(events):
                d=dict(np.load(run/f'step_decision_{index:03d}.npz'))
                d['actions']=normalize_actions(d['actions'],event,arguments)
                context_z=encode(parent,artifact,device,d['pixels'],d['proprio'],architecture)
                end=next_unknown_clock(index,events,boundaries,data['clock'][-1])
                for level,times in TIMES.items():
                    ids,mask=target_indices(data['clock'],event['clock'],end,times)
                    if not mask.any():continue
                    physical=localize(data['state'][ids],d['origin'])
                    target=np.c_[latent[level][ids].numpy(),physical]
                    target[~mask]=0.
                    records[split][level].append(dict(context=torch.from_numpy(d['context']),
                        latent=context_z[level].cpu(),action=torch.from_numpy(d['actions'][event['selected']]),
                        target=torch.from_numpy(target),mask=torch.from_numpy(mask),
                        seed=torch.tensor(case['seed']),step=torch.tensor(index)))
        folder=out/architecture;folder.mkdir()
        for split,levels in records.items():
            if any(not rows for rows in levels.values()):
                raise ValueError(f'No eligible step windows in {split}; collect at least3 independently seeded episodes')
            result={level:{k:torch.stack([r[k] for r in rows]) for k in rows[0]}
                    for level,rows in levels.items()}
            torch.save(result,folder/f'{split}.pt')
        del parent;torch.cuda.empty_cache()
    aux,aux_audit=auxiliary_data(torch.device('cpu'))
    torch.save(aux,out/'auxiliary.pt')
    (out/'data_audit.json').write_text(json.dumps(dict(episodes=audit[:len(cases)],
        parent=metadata,auxiliary=aux_audit,real_sessions_split_as_archived=True,
        observed_physical_targets_only=True,next_unknown_action_censors_targets=True,
        known_internal_feedback_audited=True,initial_forward_action_from_archived_known_arguments=True,action_boundary_audit_contract=CONTRACT,
        no_terminal_padding=True,success_or_failure_labels_used_for_loss=False),indent=2)+'\n')
    first=torch.load(out/'hierarchy/train.pt',map_location='cpu',weights_only=False)
    coverage={}
    for level,d in first.items():
        for kind,selection in [('cross',d['action'][:,15]>.5),
                               ('forward',d['action'][:,14]>.5),
                               ('lateral',(d['action'][:,14]<.5)&(d['action'][:,15]<.5))]:
            m=d['mask'][selection]
            coverage[f'{kind}_level{level}']=dict(windows=len(m),complete_horizon_windows=int(m.all(-1).sum()))
    (out/'action_schema.json').write_text(json.dumps(dict(schema=SCHEMA,action_fields=ACTION_FIELDS,
        physical_state_fields=STATE_FIELDS,coordinates='Measured ankle-mean local origin,world axes',
        train_target_coverage=coverage,known_configuration_not_hidden_plant=True),indent=2)+'\n')
    return metadata


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--collection',type=Path,nargs='+',required=True)
    p.add_argument('--updates',type=int,default=600)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--wait-for-collection',action='store_true')
    a=p.parse_args();out=a.out.resolve();collections=[c.resolve() for c in a.collection]
    if not out.is_relative_to((w.ROOT).parent) or not torch.cuda.is_available():
        raise ValueError('Workspace/private CUDA required')
    if a.wait_for_collection:
        while any(not (c/'summary.json').exists() for c in collections):time.sleep(5)
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    w.SCHEMA=SCHEMA
    paths=[Path(__file__),Path(w.__file__),w.ROOT/'simulation/bruce_common_capture_skill_data.py',
           w.ROOT/'simulation/bruce_shared_macro_jepa.py',w.ROOT/'simulation/bruce_motor_jepa.py',
           w.T/'offline_motor_sensor_v1/motor_sensor.h5']
    paths += [c/n for c in collections for n in ('protocol.json','summary.json')]
    for c in collections:
        protocol=relocate_recorded_paths(json.loads((c/'protocol.json').read_text()))
        for case in protocol['cases']:
            run=Path(case['run'])
            paths += [run/n for n in ('result.json','step_decisions.jsonl','step_observations.npz')]
            paths += list(run.glob('step_decision_*.npz'))+[Path(case['arguments'])]
    hashes={str(path):w.sha(path) for path in paths}
    protocol=dict(schema=SCHEMA,candidate_family=FAMILY,collections=[str(c) for c in collections],
        updates=a.updates,seeds=a.seeds,frozen_sha256=hashes,
        fixed_option_contract=CONTRACT,
        legacy_adapter='Profile8 post-crouch capture aliases profile9;known initial forward option adapted;raw data unchanged',validation_controller_development_seen=True,strong_rule_cross_clearance_m=.01,route_policy='Observed-height rule shared by all methods;not learned route selection',common_start_matched_capture=True,
        initial_duration_semantics='Nominal bounds; known sensor feedback chooses trailing duration in[.25,.4]s',
        prediction_horizon_initial3p2_remaining0p96=True,
        matched_trainable_predictor_capacity=True,backbone_total_capacity_not_equal=True,
        frozen_visual_parent_seed42=True,readout_initialization_seeds=a.seeds,
        main_batch32_aux_batch16=True,auxiliary_weight=.25,
        real_shared_encoder_auxiliary_with_matched_sim_only=True,
        no_success_label_loss=True,no_future_feedback_motor_requests_as_planner_inputs=True,
        fixed_last_weights=True,PPO=False,hardware=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    prepare(out,collections)
    coverage=relocate_recorded_paths(json.loads((out/'action_schema.json').read_text()))['train_target_coverage']
    if coverage['cross_level3']['complete_horizon_windows']==0:
        raise ValueError('No complete3.2sec cross future; do not train unsupported coarse cross predictions')
    rows=[]
    for seed in a.seeds:
        for architecture in ('hierarchy','flat'):
            for mode in ('mixed','sim_only'):
                rows.append(w.train(out,architecture,mode,seed,a.updates))
    changed=[path for path,h in hashes.items() if w.sha(Path(path))!=h]
    summary=dict(results=rows,all_arms_complete=len(rows)==4*len(a.seeds),
        frozen_input_integrity=not changed,changed=changed)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if changed:raise ValueError('Training input/source changed')


if __name__=='__main__':main()
