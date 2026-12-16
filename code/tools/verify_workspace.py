from pathlib import Path
import sys,json,hashlib,zipfile,numpy as np,h5py,unittest
B=Path('/home/user/桌面/H-JEPA');C=B/'code';A=B/'logs/research_layout_20261209';sys.path[:0]=[str(C/'simulation'),str(C/'control'),str(C/'tools')]
from simulation_project import relocate,read,MODELS
from layout_runtime import archive_run_logs
from project_paths import recorded_path
models=read(MODELS/'protocol.json');errors=[];episodes=0;train=set();val=set()
for directory in map(Path,relocate(models['collections'])):
 for row in read(directory/'protocol.json')['cases']:
  episodes+=1;run=recorded_path(row['run'])
  for name in ['result.json','step_decisions.jsonl','step_observations.npz']:
   if not (run/name).is_file():errors.append(str(run/name))
  (train if row['split']=='train' else val).add(row['seed'])
  with zipfile.ZipFile(run/'step_observations.npz') as z:
   shapes={}
   for key in ['clock','state','pixels']:
    with z.open(key+'.npy') as handle:
     version=np.lib.format.read_magic(handle);shape,_,_=np.lib.format._read_array_header(handle,version);shapes[key]=shape
   assert shapes['clock'][0]==shapes['state'][0]==shapes['pixels'][0]
  assert (run/'step_observations.npz').resolve().is_relative_to(B/'data')
assert not errors and not train&val
with h5py.File(C.parent/'results/experiments/bruce_hjepa_thesis_20261204/offline_motor_sensor_v1/motor_sensor.h5','r') as f:assert 'episodes' in f
result=dict(collections=len(models['collections']),episodes=episodes,train_val_seed_disjoint=True,real_auxiliary_readable=True,observations_physically_in_data=True,errors=errors)
(A/'training_data_check.json').write_text(json.dumps(result,indent=2)+'\n')
suite=unittest.TestSuite()
for pattern in ['test_bruce_common_capture_data.py','test_bruce_contact_event_encoding.py','test_physical_hierarchy.py']:
 suite.addTests(unittest.TestLoader().discover(str(C/'tests'),pattern=pattern))
tested=unittest.TextTestRunner(verbosity=1).run(suite);assert tested.wasSuccessful()
(A/'tests.json').write_text(json.dumps(dict(tests=tested.testsRun,passed=True),indent=2)+'\n')
before=read(B/'logs/layout_migration_20261209/data_and_models_before.json');changed=[];missing=[]
for rel,digest in before.items():
 p=recorded_path(C/rel)
 if not p.is_file():missing.append(rel);continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 if h.hexdigest()!=digest:changed.append(rel)
(A/'model_report_hashes.json').write_text(json.dumps(dict(checked=len(before),changed=changed,missing=missing),indent=2)+'\n')
assert not changed and not missing
for run in (B/'results/runs').iterdir():
 if run.is_dir():archive_run_logs(run)
print(json.dumps(dict(episodes=episodes,hashes_checked=len(before),hashes_changed=len(changed),missing=len(missing),tests=tested.testsRun)))
