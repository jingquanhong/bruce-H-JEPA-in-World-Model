"""All-outcome campaign export and attributable prediction/decision diagnostics."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

import bruce_step_worldmodel as w
from bruce_contact_event_verification import write,sha
from bruce_contact_event_sim import prediction_scope,FINE_TIMES
from bruce_event_prediction_test import metrics,paired_bootstrap
from bruce_event_repair_observations import windows as observed_windows,audit_case
from bruce_event_representation_check import rank_statistics
from bruce_event_repair_model import RepairModel
from bruce_event_repair_sim import capture_cost
from bruce_robust_event_capture_sim import PhaseAwareRuntime
from bruce_step_delivery import audit,archive

ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'
MODES=['hierarchy','flat','no_topdown']


def compare(rows,other):
    wins=losses=ties=0
    for seed in sorted({r['seed'] for r in rows}):
        h=next(r for r in rows if r['variant']=='hierarchy' and r['seed']==seed)
        b=next(r for r in rows if r['variant']==other and r['seed']==seed)
        if h['success'] and not b['success']:wins+=1
        elif b['success'] and not h['success']:losses+=1
        else:ties+=1
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return dict(wins=wins,losses=losses,ties=ties,paired_conditions=wins+losses+ties,
                exact_two_sided_p=p,exploratory_multiple_comparisons=True)


def load_models(folder,mode):
    models=[]
    for seed in [42,43,44]:
        path=folder/f'{mode}_s{seed}/last.pt'
        checkpoint=torch.load(path,map_location='cuda',weights_only=False)
        model=RepairModel(mode).to('cuda');model.load_state_dict(checkpoint['state_dict'],strict=True)
        model.eval().requires_grad_(False);models.append(model)
    return models


@torch.no_grad()
def representation(models,data_folder,out):
    data=torch.load(data_folder/'val.pt',weights_only=False)
    model=models['hierarchy'][0];joint=[];visual=[];original=[]
    parent,artifact,device,_=w.load_parent('hierarchy')
    for start in range(0,len(data['context']),16):
        d={k:v[start:start+16].to('cuda') for k,v in data.items()}
        z,v=model.observe(d['pixels'],d['proprio'],d['context'])
        joint.append(z[3][:,-1].cpu().numpy());visual.append(v[3][:,-1].cpu().numpy())
        for pixels,proprio in zip(d['pixels'].cpu().numpy(),d['proprio'].cpu().numpy()):
            original.append(w.encode(parent,artifact,device,pixels,proprio,'hierarchy')[3][-1].cpu().numpy())
    del parent;torch.cuda.empty_cache()
    result={'original_H_visual':rank_statistics(original),'adapted_H_visual':rank_statistics(np.concatenate(visual)),
            'adapted_joint_observation':rank_statistics(np.concatenate(joint))}
    write(out/'representation_rank.json',dict(metrics=result,split='Development validation only',
        note='Joint rank includes observable proprioception;its increase alone does not prove visual or hierarchy contribution'))
    return result


@torch.no_grad()
def prediction_test(rows,models,folder,out):
    windows,zero_target=observed_windows([r for r in rows if r['variant']=='rule'])
    if not windows:
        result=dict(available=False,reason='No event targets;all raw failures preserved',zero_event_supervision_sources=zero_target)
        write(out/'prediction_test.json',result);return result
    from bruce_contact_event_model import EventRuntime
    parent_card=relocate_recorded_paths(json.loads((P/'common_capture_worldmodels_v1/data_audit.json').read_text()))['parent']['hierarchy']
    old=EventRuntime(P/'event_representation_v3/models/scaled_h','hierarchy',parent_card)
    predictions={mode:[] for mode in MODES};predictions['old_event']=[]
    predictions['hierarchy_same_weights_no_connection']=[]
    ranking=[];sources=[]
    with prediction_scope('common_start_capture_feedback24_v12',FINE_TIMES):
        base=PhaseAwareRuntime(P/'common_capture_worldmodels_v1','hierarchy')
        for row in windows:
            d=row['data'];actions=d['actions'].copy();count=len(actions)
            # Runtime sees raw known action descriptors; no future samples enter
            # this branch. Rule targets are evaluated only after predictions.
            batch={k:torch.as_tensor(np.asarray(value).copy(),device='cuda')[None].expand(count,*np.asarray(value).shape)
                   for k,value in [('context',d['context']),('pixels',d['pixels']),('proprio',d['proprio'])]}
            batch['action']=torch.as_tensor(actions,device='cuda')
            original=base.forecast(d['context'],d['proprio'],d['pixels'],actions)
            base_scores,_=base.score(original,actions)
            z=w.encode(base.parent,base.artifact,base.device,d['pixels'],d['proprio'],'hierarchy')
            old_pred=old.forecast(d['context'],{k:v.cpu().numpy() for k,v in z.items()},actions)
            remaining=np.all(actions[:,7:10]==0)
            event_count=2 if remaining else 4
            all_predictions={'old_event':old_pred}
            for mode in MODES:
                all_predictions[mode]=np.stack([(m(batch)[0]*m.ystd+m.ymean).cpu().numpy() for m in models[mode]])
            counterfactual=[]
            for m in models['hierarchy']:
                old_mode=m.mode
                try:
                    m.mode='no_topdown'
                    counterfactual.append((m(batch)[0]*m.ystd+m.ymean).cpu().numpy())
                finally:m.mode=old_mode
            all_predictions['hierarchy_same_weights_no_connection']=np.stack(counterfactual)
            # Rule policies use index1 in the common candidate bank. Prefer the
            # recorded index to avoid assumptions on bank size or phase.
            event=relocate_recorded_paths(json.loads((Path(row['run'])/'step_decisions.jsonl').read_text().splitlines()[row['decision']]))
            selected=event['selected']
            for mode,values in all_predictions.items():predictions[mode].append(values[:,selected].mean(0))
            scores={mode:capture_cost(values[...,:event_count,:],actions)[0] for mode,values in all_predictions.items()}
            ranking.append(dict(seed=row['seed'],run=row['run'],decision=row['decision'],
                base_fixed_selected=int(np.argmin(base_scores)),
                added_event_selected={mode:int(np.argmin(base_scores+value)) for mode,value in scores.items()},
                added_event_cost={mode:value.tolist() for mode,value in scores.items()},
                base_scores=base_scores.tolist(),common_observation_for_all_arms=True))
            sources.append({k:row[k] for k in ['run','decision','seed','family']})
        del base;torch.cuda.empty_cache()
    predictions={k:np.stack(v) for k,v in predictions.items()}
    truth=np.stack([r['target'] for r in windows]);mask=np.stack([r['mask'] for r in windows]);seeds=np.array([r['seed'] for r in windows])
    np.savez_compressed(out/'event_predictions.npz',truth=truth,mask=mask,seeds=seeds,**predictions)
    write(out/'prediction_sources.json',sources);write(out/'common_observation_rankings.json',ranking)
    # The bootstrap helper uses a scaled_h label; alias explicitly to keep the
    # established paired estimator, without changing method identities in data.
    bootstrap=paired_bootstrap(dict(predictions,scaled_h=predictions['hierarchy']),truth,mask,seeds)
    result=dict(available=True,metrics={k:metrics(v,truth,mask,seeds) for k,v in predictions.items()},
        third_event_paired_noise_seed_bootstrap=bootstrap,source_runs=len({r['run'] for r in windows}),windows=len(windows),
        selection_changes_vs_fixed={mode:sum(r['added_event_selected'][mode]!=r['base_fixed_selected'] for r in ranking) for mode in predictions},
        hierarchical_connection_selection_changes=sum(r['added_event_selected']['hierarchy']!=r['added_event_selected']['hierarchy_same_weights_no_connection'] for r in ranking),
        common_rule_trajectory_observations=True,test_used_for_fitting=False,
        zero_event_supervision_sources=zero_target,
        counterfactual_same_weights_is_posthoc_mechanism_probe_not_new_physical_trials=True)
    write(out/'prediction_test.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    a=p.parse_args();campaign=a.campaign.resolve();folder=a.models.resolve();out=campaign/'report'
    if out.exists():raise FileExistsError('Preserve partial report and inspect before rerendering')
    out.mkdir()
    qualification=relocate_recorded_paths(json.loads((campaign/'qualification.json').read_text()))
    stage_rows={}
    for stage in ['development','development_retry','test','stress']:
        path=campaign/stage/'summary.json'
        if path.exists():stage_rows[stage]=relocate_recorded_paths(json.loads(path.read_text()))['results']
    audited={stage:[audit_case(r) for r in rows if not r['software_error']] for stage,rows in stage_rows.items()}
    groups={};comparisons={};exports={}
    for stage,rows in audited.items():
        groups[stage]={variant:dict(successes=sum(bool(r['success']) for r in rows if r['variant']==variant),
            trials=sum(r['variant']==variant for r in rows),
            qualified_crossing=sum(r['success'] and r['route']=='cross' for r in rows if r['variant']==variant),
            qualified_horizontal_bypass=sum(r['success'] and r['route']=='bypass' for r in rows if r['variant']==variant),
            failures=dict(Counter(r['outcome'] for r in rows if r['variant']==variant and not r['success'])))
            for variant in ['rule','fixed_h','old_event',*MODES]}
        comparisons[stage]={other:compare(rows,other) for other in ['rule','fixed_h','old_event','flat','no_topdown']}
        exports[stage]=archive(stage_rows[stage],out,('test_' if stage in ['test','stress'] else 'development_')+stage)
    collection=relocate_recorded_paths(json.loads((campaign/'collection/summary.json').read_text()))['results']
    exports['collection']=archive(collection,out,'development_collection')
    models={mode:load_models(folder,mode) for mode in MODES}
    rank=representation(models,campaign/'fit_data',out)
    prediction={}
    for stage in ['test','stress']:
        if stage not in stage_rows:continue
        target=out/f'{stage}_prediction';target.mkdir()
        prediction[stage]=prediction_test(stage_rows[stage],models,folder,target)
    report=dict(groups=groups,paired_comparisons=comparisons,exports=exports,qualification=qualification,
        prediction=prediction,representation=rank,results=audited,
        original_report_immutable=True,PPO=False,hardware=False,whole_project_complete=False,
        same_common_fixed_H_and_macro_base=True,flat_scope='Flat event adapter,not full-stack Flat baseline',
        self_supervision='Observed future event images/sensors and archived real local motor/sensor targets;no outcome loss',
        confidence_not_certified=True,pretrained_initialization_seed42_shared=True,
        high_level_paper_acceptance_or_method_superiority_not_assumed=True)
    write(out/'report.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,max(len(groups),1),figsize=(6*max(len(groups),1),4),squeeze=False,constrained_layout=True)
    for ax,(stage,g) in zip(axes[0],groups.items()):
        labels=list(g);ax.bar(labels,[g[k]['successes']/max(g[k]['trials'],1) for k in labels])
        for i,k in enumerate(labels):ax.text(i,g[k]['successes']/max(g[k]['trials'],1)+.02,f"{g[k]['successes']}/{g[k]['trials']}",ha='center',fontsize=8)
        ax.set(title=stage,ylim=(0,1.15),ylabel='Qualified success');ax.tick_params(axis='x',rotation=35)
    fig.savefig(out/'success_comparison.png',dpi=170);plt.close(fig)
    for stage,result in prediction.items():
        if not result.get('available'):continue
        fig,axes=plt.subplots(2,1,figsize=(11,7),constrained_layout=True)
        names=list(result['metrics'])
        for ax,key,label in zip(axes,['foot_RMSE_m','time_MAE_s'],['Foot RMSE (mm)','Time MAE (ms)']):
            for i,name in enumerate(names):
                ax.bar(np.arange(1,5)+(i-(len(names)-1)/2)*.13,
                    [np.nan if r[key] is None else r[key]*1000 for r in result['metrics'][name]],width=.12,label=name)
            ax.set(xticks=[1,2,3,4],xlabel='Contact event',ylabel=label);ax.grid(axis='y',alpha=.2)
        axes[0].legend(ncol=2,fontsize=8);fig.suptitle(f'{stage}: same independent rule observations for every predictor')
        fig.savefig(out/f'{stage}_prediction_comparison.png',dpi=170);plt.close(fig)
    lines=['接触事件多尺度JEPA适配：后台批次结果（不冒充整个项目完成）',
        json.dumps(groups,ensure_ascii=False,indent=2),
        '原HJEPA编码器在新开发数据上自监督适配；未来图像只作EMA目标，真实局部传感/电机历史辅助共享编码器，不编造真机视觉。',
        '新头由长时未来潜变量条件化短时预测；no_topdown保留相同参数与损失预算但关闭连接。Flat仅指共同H底座上的平坦事件适配器。',
        '所有候选使用相同的接触事件捕获评分与原固定时域评分；所有电机、碰撞、倾角、支撑、末端回稳检查不变。',
        '评价分开发、冻结与压力测试，不混入旧192/30/56回合统计。独立预测、共同观测下排序影响与实际成功分别报告。',
        '接触事件误差改进、层级连接作用和控制收益必须分别看数据；没有收益或失败同样保留，不能把表征秩增加等同方法有效。',
        '三组适配随机种子共享原始预训练种子42，不是三次从零独立训练。仅有限组合几何与假定扰动，无真机泛化保证。',
        '数据、视频、权重、命令与图表均在本目录和各原始运行目录；详细结论见report.json及test_prediction/prediction_test.json。']
    (out/'results_notes.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'groups':groups,'report':str(out/'results_notes.txt')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
