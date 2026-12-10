"""Learned macro route choice before the qualified common-start executor.

The route is selected from sensor history by option-conditioned forecasts.
Both candidate macros contain the identical fixed rule micro feedback used
during collection. No simulator state is available to the route predictor.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import bruce_common_capture_model_sim as common
import bruce_macro_route_model as macro

Base = common.executor.LateralCaptureBypass
METHOD='rule'; MODELS=None


class MacroRouteTasks(Base):
    def prepare(self, est, **kwargs):
        clock=float(est['time_stamp'][0])-.6
        if clock<2.7-1e-8:return
        if not hasattr(self,'original_route'):
            supervisor=common.known.a.e.base.SUPERVISOR
            origin=common.known.a.e.margin.multi.anchors_from_est(est).mean(0)
            candidates=macro.actions(self.config,origin)
            context=common.known.a.e.base.relative(np.asarray(supervisor.states[-9:]),origin)
            proprio=np.asarray(supervisor.proprio[-9:]);pixels=np.asarray(supervisor.rgb[-9:])
            requested=getattr(self.config,'step_route','auto');predictions=None;scores=None;uncertainty=None
            if requested!='auto':selected=['cross','bypass'].index(requested);selection='Forced route for counterfactual collection'
            elif METHOD=='rule':selected=int(self.config.height>.045);selection='Strong observed-height rule'
            else:
                if not hasattr(self,'macro_runtime'):self.macro_runtime=macro.Runtime(MODELS,METHOD)
                predictions=self.macro_runtime.forecast(context,proprio,pixels,candidates)
                scores,uncertainty=macro.route_score(predictions,candidates)
                selected=int(np.argmin(scores));selection='Self-supervised option-conditioned forecast'
            route=['cross','bypass'][selected];self.config.step_route=route
            n=getattr(self,'macro_count',0);self.macro_count=n+1
            arrays=dict(context=context,proprio=proprio,pixels=pixels,actions=candidates,origin=origin)
            if predictions is not None:arrays.update({f'prediction_{k}':v for k,v in predictions.items()})
            np.savez_compressed(Path(self.config.out)/f'macro_route_{n:03d}.npz',**arrays)
            event=dict(clock=clock,last_observation_s=supervisor.clocks[-1],selected=selected,route=route,
                method=METHOD,selection=selection,scores=None if scores is None else scores.tolist(),
                uncertainty=None if uncertainty is None else uncertainty.tolist(),
                observed_height_m=self.config.height,known_fixed_rule_micro_feedback=True,
                future_observations_used=False,hidden_plant_parameters_used=False)
            with (Path(self.config.out)/'macro_route_decisions.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        return super().prepare(est,**kwargs)


def install_minimum_duration(seconds):
    if not 0.<=seconds<=18.:raise ValueError('Invalid minimum observation duration')
    if not seconds:return
    import mujoco_crossing_env as physics
    original=physics.MujocoCrossingEnv
    class ObserveLonger(original):
        def step(self,action):
            # Delay successful termination only. Fall, actuator and collision
            # qualification remain unchanged; the final3sec hold is measured.
            if self.elapsed*.02<seconds-3.:self.hold.zero_()
            return super().step(action)
    physics.MujocoCrossingEnv=ObserveLonger


def main():
    global METHOD,MODELS
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--route-method',choices=('rule','flat','hierarchy'),default='rule')
    parser.add_argument('--route-models',type=Path)
    parser.add_argument('--minimum-duration',type=float,default=0.)
    args,rest=parser.parse_known_args();METHOD=args.route_method;MODELS=args.route_models
    if METHOD!='rule' and MODELS is None:raise ValueError('Route weights required')
    sys.argv=[sys.argv[0],*rest,'--method','rule']
    install_minimum_duration(args.minimum_duration)
    common.executor.LateralCaptureBypass=MacroRouteTasks
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:common.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy'].update(macro_route_method=METHOD,
                learned_route_selection=METHOD in ('hierarchy','flat'),fixed_rule_micro_feedback=True,
                minimum_trial_duration_s=args.minimum_duration)
            source=Path(__file__);r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
