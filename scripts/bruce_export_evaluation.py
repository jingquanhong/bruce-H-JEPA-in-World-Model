"""Archive test trajectories without making them training data."""
import argparse,json,sys
from pathlib import Path
import h5py
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from export_native_crossing_hjepa import export,file_digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    m=json.loads((a.suite/'manifest.json').read_text());runs=[Path(c['settings']['out']) for c in m['cases']]
    export(runs,a.out)
    with h5py.File(a.out,'r+') as f:
        metadata=json.loads(f.attrs['metadata']);metadata.update(partition='evaluation_only_do_not_train',
            suite=str(a.suite.resolve()),protocol_sha256=file_digest(a.suite/'manifest.json'),
            whole_condition_grouping='family x height x seed; all methods are paired branches',
            used_for_model_fitting=False)
        f.attrs['metadata']=json.dumps(metadata,ensure_ascii=False);f.attrs['partition']='evaluation_only_do_not_train'
    card=json.loads(a.out.with_suffix('.json').read_text());card.update(metadata);card['sha256']=file_digest(a.out)
    a.out.with_suffix('.json').write_text(json.dumps(card,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:card[k] for k in ['episodes','success_episodes','failure_episodes','partition','sha256']},indent=2))


if __name__=='__main__':main()
