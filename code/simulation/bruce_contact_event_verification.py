"""Synchronized decision benchmark and matched event-readout ablations.

Uses only already archived development observations. No fresh physics, hardware,
PPO, controller edits or overwriting previous experiments.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import numpy as np
import torch
import bruce_step_worldmodel as w
from bruce_robust_event_capture_sim import PhaseAwareRuntime
from bruce_contact_event_model import EventRuntime, fit, features
from bruce_contact_event_sim import prediction_scope, FINE_TIMES
from bruce_contact_event_encoding import shared_encoding_scope

ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'
SCHEMA='common_start_capture_feedback24_v12'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def synchronized(function):
    torch.cuda.synchronize()
    begin=time.perf_counter()
    value=function()
    torch.cuda.synchronize()
    return value,time.perf_counter()-begin


def calculate(runtime,event,d,variant,event_count):
    scope=shared_encoding_scope() if variant=='shared' else nullcontext(None)
    with scope as counts:
        predictions=runtime.forecast(d['context'],d['proprio'],d['pixels'],d['actions'])
        scores,uncertainty=runtime.score(predictions,d['actions'])
        if variant!='fixed':
            z=w.encode(runtime.parent,runtime.artifact,runtime.device,d['pixels'],d['proprio'],runtime.architecture)
            ep=event.forecast(d['context'],{l:z[l].cpu().numpy() for l in (2,3)},d['actions'])
            predictions['contact_events']=ep
            scores=scores+event.score(ep[...,:event_count,:])
        return dict(predictions=predictions,scores=scores,selected=int(np.argmin(scores)),counts=counts)


def samples(study):
    report=relocate_recorded_paths(json.loads((study/'report/report.json').read_text()))
    result=[]
    # Two cross and two bypass contexts, including late-cycle decisions. Use
    # common fixed-H observations for every architecture and implementation.
    for seed in (97201,97202,97203,97204):
        row=next(r for r in report['results'] if r['seed']==seed and r['variant']=='fixed_h')
        run=Path(row['run'])
        events=[json.loads(line) for line in (run/'step_decisions.jsonl').read_text().splitlines()]
        indices=sorted({0,len(events)-1})
        for index in indices:
            d=dict(np.load(run/f'step_decision_{index:03d}.npz'))
            e=events[index]
            remaining=e['kind']=='cross' and np.allclose(d['actions'][:,7:10],0.)
            result.append(dict(id=f's{seed}_d{index}',run=str(run),decision=index,data=d,
                event_count=2 if remaining else 4,kind=e['kind'],seed=seed))
    return result


def benchmark(out,study,repeats):
    contexts=samples(study)
    rows=[];equivalence=[];ranking=[]
    parent_card=relocate_recorded_paths(json.loads((P/'common_capture_worldmodels_v1/data_audit.json').read_text()))['parent']
    try:
        gpu_jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        gpu_jobs='unavailable'
    for line in gpu_jobs.splitlines():
        if line.strip() and line!='unavailable' and int(line.split(',')[0])!=os.getpid():
            raise RuntimeError('Another GPU compute process is present;do not call this exclusive timing: '+line)
    for architecture in ('hierarchy','flat'):
        with prediction_scope(SCHEMA,FINE_TIMES):
            runtime=PhaseAwareRuntime(P/'common_capture_worldmodels_v1',architecture)
            event=EventRuntime(study/'event_models',architecture,parent_card[architecture])
            for sample in contexts:
                d=sample['data'];n=sample['event_count']
                original=calculate(runtime,event,d,'duplicate',n)
                shared=calculate(runtime,event,d,'shared',n)
                diffs={str(k):float(np.max(np.abs(original['predictions'][k]-shared['predictions'][k])))
                       for k in original['predictions']}
                equal=all(np.array_equal(original['predictions'][k],shared['predictions'][k]) for k in original['predictions'])
                scores_equal=np.array_equal(original['scores'],shared['scores'])
                if not equal or not scores_equal or original['selected']!=shared['selected']:
                    raise ValueError('Shared encoding changed predictions or selection')
                equivalence.append(dict(architecture=architecture,context=sample['id'],bit_identical_predictions=equal,
                    bit_identical_scores=bool(scores_equal),selected=shared['selected'],max_abs_diff=diffs,cache=shared['counts']))
                if architecture=='hierarchy':
                    fixed=calculate(runtime,event,d,'fixed',n)
                    event_delta=original['scores']-fixed['scores']
                    sorted_scores=np.sort(fixed['scores'])
                    ranking.append(dict(context=sample['id'],fixed_selected=fixed['selected'],event_selected=original['selected'],
                        base_scores=fixed['scores'].tolist(),event_addition=event_delta.tolist(),
                        fixed_best_runner_up_gap=float(sorted_scores[1]-sorted_scores[0]),
                        event_score_range=float(np.ptp(event_delta))))
                for variant in ('fixed','duplicate','shared'):
                    for _ in range(3):calculate(runtime,event,d,variant,n)
                schedule=[v for _ in range(repeats) for v in ('fixed','duplicate','shared')]
                np.random.default_rng(20261207+sample['seed']).shuffle(schedule)
                for variant in schedule:
                    _,seconds=synchronized(lambda:calculate(runtime,event,d,variant,n))
                    rows.append(dict(architecture=architecture,context=sample['id'],variant=variant,seconds=seconds))
        del runtime
        torch.cuda.empty_cache()
    groups={}
    for architecture in ('hierarchy','flat'):
        for variant in ('fixed','duplicate','shared'):
            values=np.array([r['seconds'] for r in rows if r['architecture']==architecture and r['variant']==variant])
            groups[f'{architecture}_{variant}']=dict(samples=len(values),median_ms=float(np.median(values)*1000),
                p95_ms=float(np.quantile(values,.95)*1000),mean_ms=float(values.mean()*1000))
    result=dict(groups=groups,measurements=rows,equivalence=equivalence,ranking=ranking,
        scope='Warm decision inference including encoding,CPU event readout,and scoring;excludes logging,model load,macro route,WBC,and physics',
        paired_causal_contexts=len(contexts),repeats_per_context_variant=repeats,warmups=3,
        GPU=torch.cuda.get_device_name(),torch_version=torch.__version__,cuda_synchronized=True,
        randomized_interleaved_calls=True,compute_process_snapshot=gpu_jobs,
        all_predictions_and_scores_bit_identical=True,no_new_physics=True,
        limited_to_desktop_not_hardware_realtime=True)
    write(out/'benchmark.json',result)
    return result


def ablations(out,study):
    rows=torch.load(study/'event_models/hierarchy_events.pt',weights_only=False)
    train_sources={r['run'] for r in rows if r['split']=='train'}
    val_sources={r['run'] for r in rows if r['split']=='val'}
    if train_sources & val_sources:raise ValueError('Source run leakage')
    models=out/'ablations';models.mkdir(exist_ok=False)
    parent,artifact,device,metadata=w.load_parent('hierarchy')
    l1=[];physical=[]
    for row in rows:
        d=dict(np.load(Path(row['run'])/f"step_decision_{row['decision']:03d}.npz"))
        # Same H parent, only its level1 representation. No flat-parent swap.
        z=w.encode(parent,artifact,device,d['pixels'],d['proprio'],'flat')[2].cpu().numpy()
        transformed=np.stack([features(d['context'],z,row['x'][j,-24:])[0] for j in range(4)])
        if not np.array_equal(transformed[:,:120],row['x'][:,:120]) or not np.array_equal(transformed[:,-24:],row['x'][:,-24:]):
            raise ValueError('A representation ablation altered observed state or known action')
        l1.append(dict(row,x=transformed))
        x=row['x'].copy();x[:,120:312]=0.
        physical.append(dict(row,x=x))
    del parent;torch.cuda.empty_cache()
    metrics={}
    for name,data in [('same_H_parent_L1',l1),('physical_action_only',physical)]:
        metrics[name]=fit(data,models/f'{name}.npz')
    original=relocate_recorded_paths(json.loads((study/'event_models/protocol.json').read_text()))
    metrics['hierarchical_event']=original['metrics']['hierarchy']
    metrics['flat_event']=original['metrics']['flat']
    result=dict(metrics=metrics,parent=metadata,source_runs_train=len(train_sources),source_runs_val=len(val_sources),
        matched_fitting='Same source partitions,targets,336feature slots,ridge penalty10,3source-seed bootstrap weights',
        physical_only_effective_capacity_smaller=True,no_success_label_loss=True,
        validation_reused_from_development=True,independent_test=False,
        inference_latency_scope_not_full_controller=True,new_real_data=False,
        no_new_full_backbone_training=True,PPO=False,hardware=False)
    write(out/'ablations.json',result)
    return result


def figures(out,bench,ablation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,architecture in zip(axes,['hierarchy','flat']):
        labels=['Fixed time','Event duplicate','Event shared']
        keys=[f'{architecture}_{v}' for v in ['fixed','duplicate','shared']]
        ax.bar(np.arange(3)-.16,[bench['groups'][k]['median_ms'] for k in keys],.32,label='Median')
        ax.bar(np.arange(3)+.16,[bench['groups'][k]['p95_ms'] for k in keys],.32,label='P95')
        ax.set(xticks=range(3),xticklabels=labels,ylabel='Decision inference (ms)',title=architecture);ax.legend()
    fig.savefig(out/'synchronized_latency.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for name,rows in ablation['metrics'].items():
        axes[0].plot(range(1,5),[r['time_MAE_s']*1000 for r in rows],marker='o',label=name)
        axes[1].plot(range(1,5),[r['foot_RMSE_m']*1000 for r in rows],marker='o',label=name)
    for ax in axes:ax.set(xlabel='Next confirmed contact event',xticks=range(1,5));ax.grid(alpha=.2)
    axes[0].set(ylabel='Time MAE (ms)',title='Development validation')
    axes[1].set(ylabel='Foot RMSE (mm)',title='Matched readout ablations');axes[1].legend(fontsize=7)
    fig.savefig(out/'representation_ablations.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=12)
    args=parser.parse_args();out=args.out.resolve()
    if not out.is_relative_to((ROOT).parent):raise ValueError('Workspace output required')
    out.mkdir(parents=True,exist_ok=False)
    def status(stage,**kw):write(out/'status.json',dict(stage=stage,pid=os.getpid(),PPO=False,hardware=False,whole_project_complete=False,**kw))
    paths=[Path(__file__),ROOT/'simulation/bruce_contact_event_encoding.py',ROOT/'simulation/bruce_contact_event_model.py',
        ROOT/'simulation/bruce_step_worldmodel.py',args.study/'event_models/protocol.json',
        args.study/'event_models/hierarchy_events.pt',args.study/'event_models/hierarchy.npz',args.study/'event_models/flat.npz']
    paths+=list((P/'common_capture_worldmodels_v1').glob('*/last.pt'))
    for sample in samples(args.study):paths+=[Path(sample['run'])/f"step_decision_{sample['decision']:03d}.npz"]
    frozen={str(p):sha(p) for p in paths}
    write(out/'protocol.json',dict(frozen_sha256=frozen,study=str(args.study),
        stages=['exclusive_synchronized_timing','matched_event_representation_ablations'],
        no_physics_during_benchmark=True,old_data_immutable=True,scope='Development mechanism verification'))
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable;do not silently call CPU timings GPU timings')
        torch.set_num_threads(1)
        status('exclusive_synchronized_benchmark')
        bench=benchmark(out,args.study,args.repeats)
        status('matched_representation_ablations')
        ablation=ablations(out,args.study)
        changed=[p for p,h in frozen.items() if sha(p)!=h]
        if changed:raise ValueError('Changed input/source: '+repr(changed))
        figures(out,bench,ablation)
        write(out/'summary.json',dict(benchmark_groups=bench['groups'],ablation_metrics=ablation['metrics'],
            source_integrity=True,all_shared_predictions_bit_identical=True,physical_replay_checked=False,
            new_full_worldmodels_trained=False,independent_test=False,whole_project_complete=False))
        status('completed',summary=str(out/'summary.json'))
        print(json.dumps(dict(stage='completed',groups=bench['groups'])),flush=True)
    except BaseException as error:
        status('failed',error=str(error),traceback=traceback.format_exc(),raw_data_retained=True)
        raise


if __name__=='__main__':main()
