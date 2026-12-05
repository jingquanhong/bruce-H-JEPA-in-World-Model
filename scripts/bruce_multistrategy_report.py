"""Report paired typed-strategy physics without promoting fallbacks to choices."""
import argparse,collections,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path);a=p.parse_args();suite=a.suite
    summary=json.loads((suite/'summary.json').read_text());rows=summary['results'];methods={};groups=collections.defaultdict(list);software=[]
    for row in rows:
        method=row['method'];m=methods.setdefault(method,dict(planned=0,physical_trials=0,successes=0,committed_choices=0,
            committed_successes=0,fallback_successes=0,selections={},by_height={},outcomes={}))
        m['planned']+=1
        if row['outcome'] in ('software_error','interrupted') or not row.get('run'):
            software.append(row['id']);continue
        run=Path(row['run']);physical=json.loads((run/'result.json').read_text());m['physical_trials']+=1;m['successes']+=int(row['success'])
        decision=json.loads((run/'typed_strategy_decision.json').read_text()) if (run/'typed_strategy_decision.json').exists() else {}
        selected=decision.get('selected');m['committed_choices']+=int(selected is not None)
        m['committed_successes']+=int(selected is not None and row['success']);m['fallback_successes']+=int(selected is None and row['success'])
        label=selected or 'existing_cross_reference';m['selections'][label]=m['selections'].get(label,0)+1
        m['outcomes'][row['outcome']]=m['outcomes'].get(row['outcome'],0)+1
        h=m['by_height'].setdefault(str(row['height']),dict(trials=0,successes=0));h['trials']+=1;h['successes']+=int(row['success'])
        groups[(row['family'],row['height'],row['seed'])].append(row)
    prefix=[]
    for condition,members in groups.items():
        values=[np.load(Path(r['run'])/'trace.npz') for r in members]
        checks={k:all(np.array_equal(values[0][k][:1000],v[k][:1000]) for v in values[1:]) for k in ('state','motor_request','tasks')}
        prefix.append(dict(condition=list(condition),methods=len(members),checks=checks,passed=all(checks.values())))
    paired={}
    for other in ('rule','flat','no_hierarchy','no_outcome'):
        wins=losses=ties=0
        for members in groups.values():
            index={r['method']:r for r in members}
            if 'hjepa' not in index or other not in index:continue
            delta=int(index['hjepa']['success'])-int(index[other]['success'])
            wins+=delta>0;losses+=delta<0;ties+=delta==0
        paired[other]=dict(hjepa_wins=wins,hjepa_losses=losses,ties=ties,significance_established=False)
    base_force_zero=all(np.max(abs(np.load(Path(r['run'])/'trace.npz')['physics'][:,3]))<1e-7 for r in rows if r.get('run'))
    report=dict(planned_episodes=len(rows),physical_conditions=len(groups),methods=methods,paired_comparisons=paired,
        software_failures=software,prefix_all_passed=all(p['passed'] for p in prefix),prefix_audit=prefix,
        all_base_forces_zero=bool(base_force_zero),frozen_integrity_match=summary['frozen_integrity_match'],
        independent_noise_seed_clusters=2,scope='Narrow10cm off-center obstacles; round/triangular;4/8cm high',
        limitations=['Only2 noise-seed clusters','8cm experts failed; no feasible8cm strategy claimed',
            '0.24s dynamics imagination; complete-option outcome is separately supervised',
            'Nominal lift-height cost is analytic and can determine ties; hierarchy contribution needs ablation',
            'No hardware qualification; no universal unseen-obstacle claim'])
    (suite/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    text='跨越／绕行联合冻结评价\n'+ '\n'.join(f"{name}: {m['successes']}/{m['physical_trials']}；选择{m['selections']}；退回原参考成功{m['fallback_successes']}" for name,m in methods.items())
    text+='\n只有两个共享扰动种子簇，不作显著性或普遍泛化结论。8cm条件没有通过的专家方案，必须保留其失败。\n'
    (suite/'联合评价说明.txt').write_text(text)
    print(text)


if __name__=='__main__':main()
