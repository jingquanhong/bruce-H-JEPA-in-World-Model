"""Sensitivity ablation of bypass_time_cost over the 32 paired autonomous conditions."""

import argparse
import json
from pathlib import Path

COSTS = [0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0]
DEFAULT_BENCH = Path('/home/user/桌面/H-JEPA/results/runs/autonomous_bench96_v1/summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench-summary', type=Path, default=DEFAULT_BENCH)
    parser.add_argument('--out', type=Path, default=DEFAULT_BENCH.parent / 'bypass_cost_ablation')
    args = parser.parse_args()

    bench = json.loads(args.bench_summary.read_text())
    base_cost = float(bench.get('bypass_time_cost', 3.5))
    records = [r for r in bench['records'] if r['method'] in ('hierarchy', 'flat')]

    rows = []
    for r in records:
        scores = r.get('macro_scores')
        if not scores or len(scores) != 2:
            jsonl = Path(r['run_dir']) / 'macro_route_decisions.jsonl'
            scores = json.loads(jsonl.read_text().splitlines()[0])['scores']
        rows.append({
            'method': r['method'],
            'expected_route': r['expected_route'],
            's_cross': float(scores[0]),
            's_bypass_raw': float(scores[1]) - base_cost,
        })

    table = []
    for cost in COSTS:
        entry = {'bypass_time_cost': cost}
        for method in ('hierarchy', 'flat'):
            m_rows = [x for x in rows if x['method'] == method]
            low = [x for x in m_rows if x['expected_route'] == 'cross']
            high = [x for x in m_rows if x['expected_route'] == 'bypass']
            low_ok = sum(1 for x in low if x['s_cross'] <= x['s_bypass_raw'] + cost)
            high_ok = sum(1 for x in high if x['s_cross'] > x['s_bypass_raw'] + cost)
            total_ok = low_ok + high_ok
            entry[method] = {
                'low_cross_correct': low_ok,
                'low_trials': len(low),
                'low_acc': low_ok / len(low) if low else 0.0,
                'high_bypass_correct': high_ok,
                'high_trials': len(high),
                'high_acc': high_ok / len(high) if high else 0.0,
                'total_correct': total_ok,
                'total_trials': len(m_rows),
                'overall_acc': total_ok / len(m_rows) if m_rows else 0.0,
            }
        table.append(entry)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        'ablation': 'bypass_time_cost_sensitivity_v1',
        'source_summary': str(args.bench_summary),
        'base_cost': base_cost,
        'conditions': len(rows) // 2,
        'sweep': table,
    }
    (out / 'ablation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        '# Bypass Time-Cost Sensitivity Ablation',
        '',
        f'Evaluated across {len(rows) // 2} paired conditions (16 low + 16 high) from `{args.bench_summary.parent.name}`.',
        '',
        '| `bypass_time_cost` | H Low (`cross`) | H High (`bypass`) | H Overall | Flat Low (`cross`) | Flat High (`bypass`) | Flat Overall |',
        '|---|---|---|---|---|---|---|',
    ]
    for e in table:
        h, f = e['hierarchy'], e['flat']
        lines.append(
            f"| {e['bypass_time_cost']:.1f} | "
            f"{h['low_cross_correct']}/{h['low_trials']} ({h['low_acc']:.1%}) | "
            f"{h['high_bypass_correct']}/{h['high_trials']} ({h['high_acc']:.1%}) | "
            f"**{h['total_correct']}/{h['total_trials']} ({h['overall_acc']:.1%})** | "
            f"{f['low_cross_correct']}/{f['low_trials']} ({f['low_acc']:.1%}) | "
            f"{f['high_bypass_correct']}/{f['high_trials']} ({f['high_acc']:.1%}) | "
            f"{f['total_correct']}/{f['total_trials']} ({f['overall_acc']:.1%}) |"
        )
    (out / 'ablation_report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
