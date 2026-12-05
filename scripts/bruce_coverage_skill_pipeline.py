"""Wait for the existing collection, then train and audit once; no duplicate sims."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
P='/home/user/miniconda3/envs/hjepa/bin/python'


def main():
    state=T/'coverage_skill_pipeline_status.json'
    def status(stage):state.write_text(json.dumps(dict(stage=stage,whole_project_complete=False,PPO=False,hardware=False))+'\n')
    if (T/'coverage_skill_worldmodels_v1').exists():raise FileExistsError('Do not duplicate existing training')
    status('waiting_for_existing36collection');deadline=time.monotonic()+1800
    while not (T/'current_controller_coverage_v1/summary.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Existing collection did not finish')
        time.sleep(2)
    status('preparing_data_and_training')
    with (T/'coverage_skill_pipeline_training.log').open('x') as log:
        subprocess.run([P,str(ROOT/'scripts/bruce_gpu_exec.py'),P,str(ROOT/'scripts/bruce_coverage_skill_training.py'),
            '--out',str(T/'coverage_skill_worldmodels_v1')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    status('forecast_audit')
    with (T/'coverage_skill_pipeline_audit.log').open('x') as log:
        subprocess.run([P,str(ROOT/'scripts/bruce_gpu_exec.py'),P,str(ROOT/'scripts/bruce_coverage_skill_forecast_audit.py'),
            '--out',str(T/'coverage_skill_forecast_validation_v1')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    status('bounded_pipeline_complete');print('Coverage collection, fitting and validation complete;overallresearchgoalsremainopen',flush=True)


if __name__=='__main__':main()
