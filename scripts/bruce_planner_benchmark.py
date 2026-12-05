"""Paired offline microbenchmark; never claims board real-time capability."""
import hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np,torch
from check_bruce_hierarchical_feedback import load_context
import bruce_hjepa as b
from hjepa_predictive_feedback import coupled_candidates
from hjepa_option_outcome import EXPERT_OPTIONS


def main():
    T,ctl,tasks,obs,past=load_context();torch.set_num_threads(1)
    old=T/'held_out_shape_v1/frozen_runtime/hjepa_predictive_feedback.py'
    spec=importlib.util.spec_from_file_location('frozen_feedback_baseline',old)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    checkpoint=T/'models/mujoco_hierarchy/l3_seed42/last.pt';model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    groups={};rng=np.random.default_rng(42)
    for count in (1,3,4):
        params=[EXPERT_OPTIONS[-1]] if count==1 else EXPERT_OPTIONS[:count]
        times={name:[] for name in ('frozen_duplicate','streamed')};errors=[]
        functions=dict(frozen_duplicate=module.coupled_candidates,streamed=coupled_candidates)
        outputs={}
        for repeat in range(14):
            for name in rng.permutation(list(functions)):
                sync();start=time.perf_counter()
                outputs[name]=functions[name](b,model,cfg,artifact,device,obs,past,tasks,ctl.estimate,2.9,params)
                sync();elapsed=time.perf_counter()-start
                if repeat>=2:times[name].append(elapsed)
            a,z=outputs['frozen_duplicate'];c,q=outputs['streamed']
            errors.append(dict(commands=float(abs(a-c).max()),latent=max(float(abs(z[k][:,:q[k].shape[1]]-q[k]).max()) for k in z)))
            np.testing.assert_allclose(a,c,atol=1e-4,rtol=1e-5)
            for k in z:np.testing.assert_allclose(z[k][:,:q[k].shape[1]],q[k],atol=1e-4,rtol=1e-5)
        measurements={name:dict(repeats=len(v),median_s=float(np.median(v)),p95_s=float(np.percentile(v,95)),samples_s=v) for name,v in times.items()}
        groups[str(count)]=dict(candidates=count,measurements=measurements,
            paired_median_speedup=float(np.median(np.array(times['frozen_duplicate'])/times['streamed'])),
            max_command_difference=max(e['commands'] for e in errors),max_latent_difference=max(e['latent'] for e in errors))
    report=dict(scope='Same observed prefix, task objects, candidate options, model and device. Each pair randomly interleaved. Two warmups excluded.',
        no_competing_ml_training_or_inference_jobs=True,context='Local desktop; optional CPU physics/rendering can share host; not Khadas.',
        historical_extra_upper_extrapolation_removed=True,
        compared_forecasts='Common trained horizons only; old short L2 generated 6 blocks but was trained for 3. New code stops at 3.',
        hardware_real_time_qualified=False,checkpoint_sha256=b.digest(checkpoint),
        frozen_implementation_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
        current_implementation_sha256=hashlib.sha256(Path(__file__).with_name('data') .joinpath('bruce/hjepa_predictive_feedback.py').read_bytes()).hexdigest(),
        device=str(device),cpu_threads=1,groups=groups)
    b.save_json(T/'planner_benchmark.json',report);print(json.dumps({k:{x:y for x,y in v.items() if x!='measurements'} for k,v in groups.items()},indent=2))


if __name__=='__main__':main()
