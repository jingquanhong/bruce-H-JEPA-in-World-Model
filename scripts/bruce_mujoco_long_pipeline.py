"""Matched 0.96s flat/hierarchical models adapted to the MuJoCo expert data."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    py='/home/user/miniconda3/envs/hjepa/bin/python'
    for name,level,parent in [('mujoco_hierarchy_long',3,'long_experiment'),('mujoco_flat_long',1,'flat_long_experiment')]:
        out=T/'models'/name;out.mkdir(parents=True,exist_ok=False)
        (out/'data').symlink_to((T/'models/mujoco_hierarchy/data').resolve(),target_is_directory=True)
        audit=json.loads((T/'models/mujoco_hierarchy/data_audit.json').read_text());audit['profile']='research_long'
        (out/'data_audit.json').write_text(json.dumps(audit,indent=2))
        commands=[
            [py,'scripts/bruce_hjepa.py','train','--out',str(out),'--epochs','15','--levels',str(level),
                '--seed','42','--batch-size','16','--pretrained',str(T/f'models/{parent}/l{level}_seed42/last.pt')],
            [py,'scripts/bruce_hjepa.py','evaluate','--checkpoint',str(out/f'l{level}_seed42/last.pt'),'--out',str(out),'--skip-test']]
        for i,cmd in enumerate(commands):
            with (T/'models'/f'{name}_{i}.log').open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (T/'models/fit_long_outcome.log').open('x') as f:
        subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python','scripts/bruce_fit_option_outcome.py',
            '--hierarchy-name','mujoco_hierarchy_long','--flat-name','mujoco_flat_long'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
