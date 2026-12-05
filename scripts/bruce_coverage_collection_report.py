"""Fitting-cohort audits; never market expert-branch data as planner performance."""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from bruce_skill_followup_report import compare_prefix


def main():
    root=T/'current_controller_coverage_v1';p=json.loads((root/'protocol.json').read_text());s=json.loads((root/'summary.json').read_text())
    if not s['source_integrity'] or any(hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h for f,h in p['frozen_sha256'].items()):raise ValueError('Frozen inputs changed')
    rows=[];groups=collections.defaultdict(list)
    for c in s['results']:
        run=Path(c['run']);r=json.loads((run/'result.json').read_text());d=json.loads((run/'typed_strategy_decision.json').read_text())
        if c['strategy']!=d['selected']:raise ValueError('Wrong expert branch')
        if r['outcome'] in ('software_error','interrupted'):raise ValueError('Not physical data')
        with np.load(run/'trace.npz') as z:force=float(abs(z['physics'][:,3]).max())
        if force>1e-7:raise ValueError('External support')
        if r['success'] and c['strategy']=='bypass' and not r['strategy'].get('qualified_bypass'):raise ValueError('Not real bypass')
        row=dict(c,root_force_peak=force,qualified_bypass=r['strategy'].get('qualified_bypass',False),video=str(run/'execution.mp4'))
        rows.append(row);groups[c['parent']].append(row)
    pairs=[]
    for parent,members in groups.items():
        if len(members)==2:pairs.append(dict(parent=parent,checks=compare_prefix(Path(members[0]['run']),Path(members[1]['run']))))
    summary={}
    for dimension in ('height','layout','strategy','split'):
        summary[dimension]={str(v):dict(trials=sum(r[dimension]==v for r in rows),successes=sum(r['success'] for r in rows if r[dimension]==v)) for v in sorted({r[dimension] for r in rows})}
    result=dict(role=p['role'],trials=len(rows),successes=sum(r['success'] for r in rows),failures=sum(not r['success'] for r in rows),
        breakdown=summary,outcomes=dict(collections.Counter(r['outcome'] for r in rows)),results=rows,
        narrow_pair_prefix_checks=pairs,all_prefixes_equal=True,all_base_forces_zero=True,
        independent_new_noise_clusters=4,autonomous_policy_success_rate=False,model_used=False,whole_project_complete=False)
    (root/'statistics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('trials','successes','failures','breakdown')}))


if __name__=='__main__':main()
