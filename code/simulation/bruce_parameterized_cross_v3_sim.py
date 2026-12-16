"""Known feedback-skill parameters for causal coarse/fine JEPA learning.

Expert data hold the initially selected capture margin for the whole skill.
The touchdown rule still recomputes timing/footholds from current sensors.
Learned control may reconsider the margin at touchdown as a new high-level
decision; all such changes are explicitly logged and censor factual targets.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import copy,hashlib,json,sys
from pathlib import Path
import numpy as np
import bruce_compact_cross_skill_sim as compact
a=compact.a;e=a.e
ORIGINAL_RAW=e.RAW_SELECT
ORIGINAL_SUPERVISOR=e.RobustEventSupervisor
CONTRACT='fixed_capture_parameter_feedback_v1'
FAMILY='parameterized_compact_cross_v3'
SCHEMA='known_feedback_skill24_remaining_v4'


def annotate(supervisor,**values):
    path=supervisor.out/'step_decisions.jsonl';lines=path.read_text().splitlines()
    row=json.loads(lines[-1]);row.update(values);lines[-1]=json.dumps(row)
    path.write_text('\n'.join(lines)+'\n');supervisor.rows[-1].update(values)


class SkillSupervisor(ORIGINAL_SUPERVISOR):
    def select(self,est,config,candidates,kind,route_height):
        if kind!='cross':return super().select(est,config,candidates,kind,route_height)
        nominal=candidates[1][1].copy()
        for i,margin in enumerate((.035,.045,.055)):
            c=copy.copy(config);c.capture_launch_margin=margin;candidates[i]=(c,nominal.copy())
        selected=ORIGINAL_RAW(self,est,config,candidates,kind,route_height)
        config.capture_launch_margin=candidates[selected][0].capture_launch_margin
        config.cross_fixed_option_margin_m=config.capture_launch_margin
        self.fixed_option_margin_m=config.capture_launch_margin
        annotate(self,feedback_skill_contract=CONTRACT,semantic_action_change=True,
            known_option_margin_m=config.capture_launch_margin)
        return selected


class FixedChoice:
    def __init__(self,index):self.index=index
    def integers(self,n):
        if n!=3:raise ValueError('Expected three declared capture choices')
        return self.index


def remaining_choice(supervisor,est,config,candidates,kind,route_height):
    remaining=kind=='cross' and config.transfer==config.swing==config.middle==0.
    mode=supervisor.config.step_method
    if not remaining or mode in ('hierarchy','flat'):
        index=ORIGINAL_RAW(supervisor,est,config,candidates,kind,route_height)
        if remaining:annotate(supervisor,feedback_skill_contract=CONTRACT,
            internal_feedback_fixed_parameter=False,semantic_action_change=True)
        return index
    margin=supervisor.fixed_option_margin_m
    index=next(i for i,(c,t) in enumerate(candidates) if abs(c.capture_launch_margin-margin)<1e-8)
    previous_rng=supervisor.rng
    supervisor.config.step_method='collect';supervisor.rng=FixedChoice(index)
    try:chosen=ORIGINAL_RAW(supervisor,est,config,candidates,kind,route_height)
    finally:supervisor.config.step_method=mode;supervisor.rng=previous_rng
    annotate(supervisor,method=mode,feedback_skill_contract=CONTRACT,
        internal_feedback_fixed_parameter=True,semantic_action_change=False,
        known_option_margin_m=margin,selection_mode='Hold known option parameter;recompute observed feedback tasks')
    return chosen


def main():
    a.AdaptiveCrossTasks=compact.CompactCrossTasks;a.FAMILY=FAMILY;a.SCHEMA=SCHEMA
    e.RobustEventSupervisor=SkillSupervisor;e.RAW_SELECT=remaining_choice
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:a.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy'].update(feedback_skill_contract=CONTRACT,
                expert_option_parameter_fixed=True,learned_parameter_reconsideration_logged=True)
            for source in [Path(__file__),Path(compact.__file__),Path(compact.center.__file__),
                Path(compact.center.recovered.__file__),Path(compact.center.captured.__file__)]:
                r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
