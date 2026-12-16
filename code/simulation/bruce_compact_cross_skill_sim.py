"""Use the measured sole heel extent for a shorter, fully cleared landing."""

from tools.project_paths import relocate as relocate_recorded_paths
import copy,hashlib,json,sys
from pathlib import Path
import numpy as np
import bruce_center_capture_cross_sim as center
a=center.a


class CompactCrossTasks(center.CenterCaptureCrossTasks):
    def cross_candidates(self,est):
        feet=a.e.margin.multi.anchors_from_est(est);rows=[]
        # The entire sole must pass the observed far face. Extra distance is
        # bounded explicitly rather than forcing a6.5cm ankle margin.
        heel=max(float(-s[:,0].min()) for s in self.soles)
        clearance=float(getattr(self.config,'cross_heel_clearance_m',.008))
        if not .005<=clearance<=.02:raise ValueError('Heel clearance outside5..20mm')
        for extra in (-.002,0.,.002):
            c=copy.copy(self.config);c.margin=heel+clearance+extra;targets=feet.copy()
            targets[:,0]=c.near+c.depth+c.margin;rows.append((c,targets))
        return rows


if __name__=='__main__':
    a.AdaptiveCrossTasks=CompactCrossTasks;a.FAMILY='compact_captured_cross_grid_v1'
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:a.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy'].update(full_sole_geometry_landing_margin=True,
                minimum_heel_clearance_m=r['arguments'].get('cross_heel_clearance_m',.008))
            for source in [Path(__file__),Path(center.__file__),Path(center.recovered.__file__),Path(center.captured.__file__)]:
                r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')
