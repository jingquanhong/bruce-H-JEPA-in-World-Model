"""Bounded report/export follow-on for the typed-strategy frozen evaluation."""
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from export_native_crossing_hjepa import export


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    status=root/'multistrategy_finalize_status.json'
    def record(stage,**kw):status.write_text(json.dumps(dict(stage=stage,overall_project_complete=False,**kw),indent=2)+'\n')
    suite=root/'typed_multistrategy_frozen_v1';record('waiting_for_joint_physics');deadline=time.monotonic()+14400
    while not (suite/'summary.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Joint physics not completed')
        time.sleep(10)
    summary=json.loads((suite/'summary.json').read_text())
    software=[r['id'] for r in summary['results'] if r['outcome'] in ('software_error','interrupted')]
    if software:record('software_failures_require_fix',failures=software);raise RuntimeError(software)
    record('export_and_report')
    subprocess.run([sys.executable,'scripts/bruce_multistrategy_report.py',str(suite)],cwd=ROOT,check=True)
    raw=root/'dataset/evaluation_typed_joint_40.h5';export([Path(r['run']) for r in summary['results']],raw,allowed_strategies=('cross','bypass'))
    card=raw.with_suffix('.json');meta=json.loads(card.read_text());meta['partition']='evaluation_only_do_not_train';card.write_text(json.dumps(meta,indent=2)+'\n')
    subprocess.run([sys.executable,'scripts/bruce_research_inventory.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'scripts/bruce_research_report.py'],cwd=ROOT,check=True)
    record('joint_evaluation_and_archive_complete',remaining='Review physical success/negative results and update project acceptance status')


if __name__=='__main__':main()
