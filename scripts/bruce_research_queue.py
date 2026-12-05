"""Bounded sequential research batches; every child is offline-only."""
import argparse,json,os,subprocess,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('protocol',type=Path);a=p.parse_args()
    protocol=json.loads(a.protocol.read_text());status=a.protocol.with_suffix('.status.json');completed=[]
    for i,step in enumerate(protocol['steps']):
        record=dict(index=i,name=step['name'],started_unix=time.time(),command=step['command'])
        status.write_text(json.dumps(dict(status='running',pid=os.getpid(),current=record,completed=completed),indent=2))
        with Path(step['log']).open('a') as f:
            run=subprocess.run(step['command'],cwd=protocol['cwd'],stdout=f,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',**step.get('environment',{})))
        record.update(finished_unix=time.time(),returncode=run.returncode);completed.append(record)
        if run.returncode:
            status.write_text(json.dumps(dict(status='software_failure',completed=completed),indent=2))
            raise RuntimeError(f"{step['name']} failed; inspect {step['log']}")
    status.write_text(json.dumps(dict(status='finished',completed=completed),indent=2))


if __name__=='__main__':main()
