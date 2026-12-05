"""Native NumPy/OSQP preview import and computation check; no robot I/O."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import osqp
from model_based_crossing import CrossingPlan
from native_dcm_landing import DCMLanding
from native_crossing_feedback import TerminalBalanceReference


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    start=time.monotonic()
    plan=CrossingPlan(np.array([0.,0.,.34]),np.array([[0.,-.06,.025],[0.,.06,.025]]),
        far=.13,height=.04,clearance=.02,landing_margin=.065,transfer=1.,swing=.5,middle=0.,
        second_swing=.5,swing_profile='cycloid',x_delay=.18,cop_outward_bias=.01)
    build_ms=1000*(time.monotonic()-start)
    samples=[plan.sample(t) for t in np.arange(0,4,.002)]
    finite=all(np.isfinite(sample[k]).all() for sample in samples for k in range(1,7))
    result=dict(hardware_actuated=False,physical_motion_test=False,numpy_version=np.__version__,
        osqp_version=osqp.__version__,pinocchio_imported='pinocchio' in sys.modules,
        genesis_imported='genesis' in sys.modules,preview_build_ms=build_ms,all_samples_finite=finite,
        residual=plan.residual,preview_solution=plan.solution.tolist(),
        limitation='Reference computation only. Build preview before motion; this is not an online replanning deadline or physical tracking/balance test.')
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='preview_solution'}))
    if not finite or result['pinocchio_imported'] or result['genesis_imported']:raise SystemExit(1)
