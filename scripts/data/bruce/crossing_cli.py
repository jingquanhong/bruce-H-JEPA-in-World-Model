"""Operator entry point on Khadas. No action defaults to read-only status."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def session():
    info=json.loads((ROOT/'current-session.json').read_text())
    pid=int(info['supervisor_pid']);folder=Path(info['folder'])
    command=Path('/proc',str(pid),'cmdline').read_bytes().replace(b'\0',b' ')
    if b'supported_crossing_launch.py' not in command or b'--run' not in command:
        raise RuntimeError('No matching onboard supervisor')
    if (folder/'finished').exists():raise RuntimeError('Session finished')
    return folder,info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='status',choices=['check','start','status','ground','cross','stop'])
    a=p.parse_args()
    if a.action=='check':
        subprocess.run(['/usr/bin/python3',str(ROOT/'supported_crossing_launch.py')],check=True)
        return
    if a.action=='start':
        gate=json.loads((ROOT/'deployment_gate.json').read_text())
        if not gate.get('allow_hardware_start',False):
            raise RuntimeError('Hardware start disabled: '+gate['reason'])
        try:
            folder,_=session()
        except (OSError,ValueError,RuntimeError):pass
        else:raise RuntimeError('An onboard session is already active: '+str(folder))
        log=(ROOT/'support-session.log').open('a')
        process=subprocess.Popen(['/usr/bin/python3','-u',str(ROOT/'supported_crossing_launch.py'),'--run'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('Starting supported pose initialization. PID',process.pid)
        return
    folder,info=session()
    state=json.loads((folder/'state.json').read_text()) if (folder/'state.json').exists() else {}
    wbc=json.loads((folder/'wbc-state.json').read_text()) if (folder/'wbc-state.json').exists() else {}
    if a.action=='status':
        print(json.dumps(dict(folder=str(folder),supervisor_pid=info['supervisor_pid'],
            phase=state.get('phase','warming'),wbc=wbc,
            supervisor_heartbeat_age_s=time.time()-(folder/'heartbeat').stat().st_mtime),indent=2))
        return
    if time.time()-(folder/'heartbeat').stat().st_mtime>.2:
        raise RuntimeError('Supervisor heartbeat stale')
    if a.action=='stop':
        (folder/'operator-stop').touch();print('Local supervised stop requested.');return
    if time.monotonic()-wbc.get('monotonic',0)>.1:
        raise RuntimeError('Controller status stale')
    if a.action=='ground':
        if state.get('phase')!='await_ground':raise RuntimeError('Robot is not waiting for grounding')
        if wbc.get('tilt_deg',90)>=8 or not all(wbc.get('contacts',[False])):
            raise RuntimeError('Keep physical support: both feet must contact ground and body tilt <8 degrees')
        (folder/'operator-ready').touch();print('Grounding acknowledged; local independent checks will gate balance.');return
    if a.action=='cross':
        if not wbc.get('active') or wbc.get('mode')!='balance' or wbc.get('stable_for_s',0)<3:
            raise RuntimeError('Wait for stable local balance before requesting one crossing')
        if (folder/'cross-consumed').exists():raise RuntimeError('One crossing already consumed in this session')
        (folder/'cross-once').touch();print('One crossing requested; onboard gates still apply.');return


if __name__=='__main__':
    try:main()
    except (OSError,ValueError,RuntimeError) as error:
        print(str(error),file=sys.stderr);sys.exit(1)
