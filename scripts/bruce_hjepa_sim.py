"""One entry for simulated crossing/bypass. Never connects to Khadas."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'
PYTHON=Path('/home/user/miniconda3/envs/nudt/bin/python')


def main():
    if Path(sys.executable).resolve()!=PYTHON.resolve():
        raise SystemExit(subprocess.run([str(PYTHON),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=ROOT).returncode)
    sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
    from obstacle_shapes import shape_spec
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--family',default='box');p.add_argument('--height',type=float,default=.04)
    p.add_argument('--depth',type=float,default=.05);p.add_argument('--width',type=float,default=.5)
    p.add_argument('--offset-y',type=float,default=0.);p.add_argument('--seed',type=int,default=21001)
    p.add_argument('--controller',choices=('hjepa','flat','fixed'),default='hjepa');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Keep outputs in the workspace')
    if out.exists() or out.with_name(out.name+'_arguments.json').exists():raise FileExistsError(out)
    spec=shape_spec(a.family,a.height,a.depth,width=a.width)
    for part in spec['parts']:
        if part['kind']=='box':part['position'][1]+=a.offset_y
        else:
            for vertex in part['vertices']:vertex[1]+=a.offset_y
    scene=out.with_name(out.name+'_scene.json');args_path=out.with_name(out.name+'_arguments.json')
    base=json.loads((T/'late_capture_margin012/chamfered_arguments.json').read_text())
    name='multistrategy_flat' if a.controller=='flat' else 'multistrategy_hierarchy';level=1 if a.controller=='flat' else 3
    exp=T/'models'/name;e=spec['envelope']
    base.update(out=str(out),seed=a.seed,obstacle_spec=str(scene),height=e['height'],near=e['near'],depth=e['far']-e['near'],obstacle_width=e['width'],
        wide_crossing_clearance=.02,clearance=.06,terminal_controller='exponential',terminal_vertical_mode='measured_stop',
        final_capture_lateral_margin=.012,terminal_contact_crouch=False,second_swing=.5,
        motion_aware_imu=True,terminal_unloaded_press_m=0.,
        hjepa_checkpoint=str(exp/f'l{level}_seed42/last.pt'),hjepa_experiment=str(exp),typed_outcome_probe=None)
    method='rule' if a.controller=='fixed' else a.controller
    command=[str(PYTHON),str(ROOT/'scripts/data/bruce/run_late_strategy_sim.py'),'--arguments',str(args_path),'--out',str(out),'--method',method]
    if a.dry_run:
        print(json.dumps(dict(command=command,arguments=base,shape=spec,hardware_access=False,
            profile='late shared transfer + motion-aware IMU + exponential terminal +12mm capture margin; limited simulation validation'),indent=2));return
    out.parent.mkdir(parents=True,exist_ok=True)
    scene.write_text(json.dumps(spec,indent=2)+'\n');args_path.write_text(json.dumps(base,indent=2)+'\n')
    process=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    if process.returncode:raise SystemExit(process.returncode)
    result=json.loads((out/'result.json').read_text())
    print(json.dumps(dict(success=result['success'],outcome=result['outcome'],strategy=result['strategy']['type'],video=str(out/'execution.mp4'),hardware_access=False),indent=2))


if __name__=='__main__':main()
