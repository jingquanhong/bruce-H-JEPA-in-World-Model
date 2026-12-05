"""Observed-state landing/DCM diagnostics; never fed back into completed trials."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from hjepa_geometry_cost import foot_bounds
from native_crossing_feedback import DCMStandingReference


def main():
    out=T/'landing_capture_diagnosis_v1';out.mkdir(exist_ok=True);rows=[]
    for suite in ('route_geometry_fresh_v1','terminal_capture_ablation_v1'):
        cases=json.loads((T/suite/'summary.json').read_text())['results']
        for c in cases:
            run=Path(c['run']);result=json.loads((run/'result.json').read_text())
            with np.load(run/'trace.npz') as z:
                state=z['state'];task=z['tasks'];raw=z['controller_proprio'];errors=z['estimation_error']
            # Sample actual logged500Hz observations at10ms; no state extrapolation.
            ids=np.flatnonzero((state[:,0]>=4.-1e-8)&(state[:,1]==0))[::5]
            obs=np.c_[raw[ids],state[ids,3:6]];bounds=foot_bounds(obs);samples=[]
            for j,i in enumerate(ids):
                com=state[i,6:9];velocity=task[i,-3:];omega=np.sqrt(9.81/max(.12,float(com[2])))
                acceleration=50*(task[i,:2]-com[:2])+10*(task[i,3:5]-velocity[:2])
                implied_cop=com[:2]-acceleration/(omega*omega);dcm=com[:2]+velocity[:2]/omega
                contact=raw[i,30:32]>.5
                points=[]
                for bound in bounds[j,contact]:
                    points.extend([[x,y] for x in (bound[0,0],bound[1,0]) for y in (bound[0,1],bound[1,1])])
                if points:
                    points=np.asarray(points);hull=points[ConvexHull(points).vertices]
                    cop_gap=np.linalg.norm(implied_cop-DCMStandingReference.project(implied_cop,hull))
                    dcm_gap=np.linalg.norm(dcm-DCMStandingReference.project(dcm,hull))
                else:cop_gap=dcm_gap=np.nan
                samples.append(np.r_[state[i,0],state[i,2],com[:2],velocity[:2],dcm,implied_cop,cop_gap,dcm_gap,contact,errors[i,4:7]])
            values=np.asarray(samples);path=out/(c['id']+'.npz')
            np.savez_compressed(path,values=values)
            outside=values[np.isfinite(values[:,10])&(values[:,10]>.005)]
            rows.append(dict(suite=suite,id=c['id'],run=str(run),success=result['success'],outcome=result['outcome'],
                samples=len(values),first_cop_outside5mm_s=float(outside[0,0]) if len(outside) else None,
                peak_cop_gap_m=float(np.nanmax(values[:,10])),peak_dcm_gap_m=float(np.nanmax(values[:,11])),
                final_com_horizontal_speed_m_s=float(np.linalg.norm(values[-1,4:6])),diagnostic=str(path)))
    report=dict(role='Posthoc observed-state landing mechanics audit;not controller qualification or learned prediction',
        columns=['t','tilt','com_x','com_y','com_vx','com_vy','dcm_x','dcm_y','implied_cop_x','implied_cop_y',
                 'cop_support_gap','dcm_support_gap','right_contact','left_contact','base_velocity_error_x','base_velocity_error_y','base_velocity_error_z'],
        samples_from_real_logged_simulation=True,future_targets_used_by_planner=False,results=rows,
        caveats=['ImpliedCoP uses constantheightLIP and nominaldouble-supportfeedback50/10;it is not physicsgroundtruthCoP',
                 'Support is convexhull of axis-alignedsoleboxes for observedcontactfeet;conservative footprint approximation',
                 'Cannot identify a unique causal failure from this diagnostic alone'],whole_project_complete=False)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
