#!/usr/bin/env python3
"""Freeze simulation code/assets/conditions and create an independent replay entry.

This bundle contains no hardware actuation entry point.
"""
import argparse,ast,hashlib,json,shutil
from pathlib import Path


def build(run,out,cpu_source=None):
    result=json.loads((run/'result.json').read_text())
    if not result['strict_success']:raise ValueError('A verified successful rollout is required')
    out.mkdir(parents=True,exist_ok=False);project=out/'project';target=project/'scripts/data/bruce';target.mkdir(parents=True)
    current=Path(__file__).resolve().parent;captured=run/'source'
    pending=['run_model_crossing']+[p.stem for p in captured.glob('*.py')];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);source=captured/(name+'.py')
        if not source.exists():source=current/(name+'.py')
        if not source.exists():continue
        shutil.copy2(source,target/source.name)
        for node in ast.walk(ast.parse(source.read_text())):
            names=([n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for module in names:
                base=module.split('.')[0]
                if (current/(base+'.py')).exists():pending.append(base)
    workspace=current.parents[2]
    assets=workspace/'BRUCE-OP-main/Simulation/models/bruce'
    model=project/'BRUCE-OP-main/Simulation/models/bruce';(model/'urdf').mkdir(parents=True);(model/'meshes').mkdir()
    import xml.etree.ElementTree as ET
    urdf=assets/'urdf/bruce_no_arms.urdf';shutil.copy2(urdf,model/'urdf'/urdf.name)
    for mesh in ET.parse(urdf).findall('.//mesh'):
        src=(urdf.parent/mesh.get('filename')).resolve();dest=model/'meshes'/src.name
        if not dest.exists():shutil.copy2(src,dest)
    if (assets/'urdf/bruce.csv').exists():shutil.copy2(assets/'urdf/bruce.csv',model/'urdf/bruce.csv')
    if cpu_source is not None:
        metadata=json.loads((run/'controller_rpc_metadata.json').read_text())
        for name,expected in metadata['source_sha256'].items():
            if hashlib.sha256((cpu_source/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('CPU source does not match executed controller: '+name)
            shutil.copy2(cpu_source/name,target/name)
        shutil.copy2(cpu_source/'crossing_core_rpc_server.py',target/'crossing_core_rpc_server.py')
        shutil.copytree(cpu_source/'assets',target/'assets')
    cfg=json.loads((run/'config.json').read_text());inputs=project/'inputs';inputs.mkdir()
    if cfg.get('hardware_profile'):
        conditions=json.loads((run/'hardware_conditions.json').read_text())
        if conditions.get('gyro_replay_file'):
            raw=Path(conditions['gyro_replay_file']);shutil.copy2(raw,inputs/'passive_imu.json');conditions['gyro_replay_file']=str((inputs/'passive_imu.json').resolve())
        if conditions.get('compute_replay_file'):
            raw=Path(conditions['compute_replay_file']);shutil.copy2(raw,inputs/'compute_durations_ms.npy');conditions['compute_replay_file']=str((inputs/'compute_durations_ms.npy').resolve())
        (inputs/'conditions.json').write_text(json.dumps(conditions,ensure_ascii=False,indent=2));cfg['hardware_profile']=str((inputs/'conditions.json').resolve())
    if cfg.get('initial_native_pose'):
        shutil.copy2(run/'initial_native_pose.json',inputs/'initial_native_pose.json')
        cfg['initial_native_pose']=str((inputs/'initial_native_pose.json').resolve())
    if cfg.get('controller_rpc'):
        shutil.copy2(Path(cfg['controller_rpc']),inputs/'controller_rpc_argv.json')
        cfg['controller_rpc']=str((inputs/'controller_rpc_argv.json').resolve())
    (out/'parameters.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    launcher='''#!/home/user/miniconda3/envs/nudt/bin/python
import argparse,ast,datetime,hashlib,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'sha256.json').read_text())
for name,digest in manifest.items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise SystemExit('Frozen file changed: '+name)
p=argparse.ArgumentParser(description='Simulation replay; default may use remote computation-only CPU; never enables motors')
p.add_argument('--out',type=Path);p.add_argument('--seed',type=int)
p.add_argument('--local-controller',action='store_true',help='Use desktop CPU; numerical differences require separate verification')
a=p.parse_args();cfg=json.loads((root/'parameters.json').read_text());script=root/'project/scripts/data/bruce/run_model_crossing.py'
if a.local_controller:
    rpc=root/'local_controller_rpc_argv.json'
    rpc.write_text(json.dumps([sys.executable,'-u',str(script.with_name('crossing_core_rpc_server.py'))]))
    cfg['controller_rpc']=str(rpc)
allowed=set()
for n in ast.walk(ast.parse(script.read_text())):
    if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument':
        allowed.update(x.value[2:].replace('-','_') for x in n.args if isinstance(x,ast.Constant) and isinstance(x.value,str) and x.value.startswith('--'))
cfg['out']=str((a.out or root.parent/('replay_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve())
if a.seed is not None:cfg['seed']=a.seed
cmd=[sys.executable,str(script)]
for k,v in cfg.items():
    if k not in allowed or v is None or v is False:continue
    cmd.append('--'+k.replace('_','-'))
    if v is not True:cmd.append(str(v))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYOPENGL_PLATFORM='egl')
print('SIMULATION_OUTPUT '+cfg['out'],flush=True)
raise SystemExit(subprocess.call(cmd,cwd=root/'project',env=env))
'''
    (out/'replay.py').write_text(launcher);(out/'replay.py').chmod(0o755)
    (out/'provenance.json').write_text(json.dumps(dict(source_run=str(run.resolve()),hardware_actuation=False,
        default_remote_CPU=bool(cfg.get('controller_rpc')),hardware_qualified=False,selected_trajectory_only=True,
        success_rate='See experiment reports; this replay is one selected simulation reference'),ensure_ascii=False,indent=2))
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    (out/'sha256.json').write_text(json.dumps(hashes,indent=2));print(out.resolve())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cpu-source',type=Path);a=p.parse_args();build(a.run,a.out,a.cpu_source)
