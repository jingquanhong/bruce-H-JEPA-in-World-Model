"""Reproducible simulation-only qualification of a frozen sensor controller.

Each case is a new process (Genesis runtime isolation), with its own source
snapshot and log. This script never connects to the robot or enables motors.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(config,out):
    configuration=json.loads(config.read_text())
    out.mkdir(parents=True,exist_ok=True)
    result=[]
    for case in configuration['cases']:
        name=case['name'];folder=out/name
        if folder.exists():raise FileExistsError(folder)
        values=configuration['controller']|case.get('overrides',{})|{'out':str(folder)}
        if values.get('state_source') not in ('native-kf','native-contact','native-rolling') or values.get('gate_source')!='observable':
            raise ValueError('Qualification cases must use sensor-only state and observable contact gate')
        command=[sys.executable,'-u',str(Path(__file__).with_name('run_native_reference_sim.py'))]
        for key,value in values.items():
            flag='--'+key.replace('_','-')
            if isinstance(value,bool):
                if value:command.append(flag)
            elif value is not None:command.extend((flag,str(value)))
        print('START',name,flush=True)
        with (out/(name+'.log')).open('x') as log:
            completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        if (folder/'result.json').exists():
            item=json.loads((folder/'result.json').read_text())
            row={key:item.get(key) for key in ('success','outcome','time_s','metrics','estimation_metrics')}
        else:row=dict(success=False,outcome='infrastructure_error',returncode=completed.returncode)
        row['name']=name;result.append(row)
        (out/'batch_result.json').write_text(json.dumps(dict(hardware_actuated=False,
            configuration=str(config.resolve()),completed=len(result),cases=result),ensure_ascii=False,indent=2)+'\n')
        print('RESULT',name,row['outcome'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.config,args.out)
