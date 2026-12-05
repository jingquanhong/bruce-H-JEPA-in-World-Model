"""Operator entry point on Khadas. No action defaults to read-only status."""
import argparse
import hashlib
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
    if b'five_cm_supported_launch.py' not in command or b'--run' not in command:
        raise RuntimeError('No matching onboard supervisor')
    if (folder/'finished').exists():raise RuntimeError('Session finished')
    return folder,info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='status',choices=['check','start','status','ground','go','cross','stop'])
    a=p.parse_args()
    if a.action=='check':
        hashes=json.loads((ROOT/'manifest.json').read_text())
        for rel,expected in hashes.items():
            if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=expected:
                raise RuntimeError('Deployment file hash mismatch: '+rel)
        profile=json.loads((ROOT/'profile.json').read_text())
        gate=json.loads((ROOT/'deployment_gate.json').read_text())
        subprocess.run(['/usr/bin/python3',str(ROOT/'five_cm_supported_launch.py')],check=True)
        print(json.dumps(dict(verified_files=len(hashes),height_m=profile['height'],
            controller_mass_scale=profile.get('controller_mass_scale',1.),
            adaptive_static_load=profile.get('adaptive_static_load',False),
            gate=gate),ensure_ascii=False,indent=2))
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
        process=subprocess.Popen(['/usr/bin/python3','-u',str(ROOT/'five_cm_supported_launch.py'),'--run'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('Starting supported pose initialization. PID',process.pid)
        return
    try:folder,info=session()
    except (OSError,ValueError,RuntimeError):
        if a.action!='status':raise
        last=ROOT/'last-session.json'
        print(json.dumps(dict(active=False,last_session=json.loads(last.read_text()) if last.exists() else None),indent=2))
        return
    state=json.loads((folder/'state.json').read_text()) if (folder/'state.json').exists() else {}
    wbc=json.loads((folder/'wbc-state.json').read_text()) if (folder/'wbc-state.json').exists() else {}
    if a.action=='status':
        print(json.dumps(dict(folder=str(folder),supervisor_pid=info['supervisor_pid'],
            phase=state.get('phase','warming'),wbc=wbc,
            supervisor_heartbeat_age_s=time.time()-(folder/'heartbeat').stat().st_mtime),indent=2))
        return
    if a.action=='stop':
        (folder/'operator-stop').touch();print('Local supervised stop requested.');return
    if time.time()-(folder/'heartbeat').stat().st_mtime>.2:
        raise RuntimeError('Supervisor heartbeat stale')
    if time.monotonic()-wbc.get('monotonic',0)>.1:
        raise RuntimeError('Controller status stale')
    if a.action in ('ground','go','cross'):
        if state.get('phase')!='await_ground':raise RuntimeError('Robot is not waiting for grounding')
        if wbc.get('tilt_deg',90)>=8 or not all(wbc.get('contacts',[False])):
            raise RuntimeError('Keep physical support: both feet must contact ground and body tilt <8 degrees')
        if a.action in ('go','cross'):
            if (folder/'cross-consumed').exists():raise RuntimeError('One crossing already consumed')
            (folder/'cross-on-activation').touch()
        (folder/'operator-ready').touch()
        print('Grounding acknowledged; one crossing after measured readiness.' if a.action!='ground' else 'Grounding acknowledged; balance-only diagnostic.');return


if __name__=='__main__':
    try:main()
    except (OSError,ValueError,RuntimeError) as error:
        print(str(error),file=sys.stderr);sys.exit(1)
