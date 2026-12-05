"""Local-only, second-support COM feedback ablation; no training or robot I/O."""
import hashlib,json,runpy,sys
from pathlib import Path
import numpy as np
from native_dcm_landing import DCMLanding
from support_relative_preview import forward_support_reference


def main():
    out = Path(sys.argv[sys.argv.index('--out')+1])
    original = DCMLanding.sample
    records = []

    def sample(self, t, reference, measured):
        result = original(self, t, reference, measured)
        result, shift = forward_support_reference(result, measured, self.plan.feet1[1])
        if result[0] == 3:
            records.append([measured.get('time',t), t, shift, reference[1][0],
                            result[1][0], measured['com'][0], measured['velocity'][0]])
        return result

    paths = [Path(__file__), Path(__file__).with_name('support_relative_preview.py')]
    sources = {p:p.read_bytes() for p in paths}
    DCMLanding.sample = sample
    try:
        runpy.run_path(str(Path(__file__).with_name('run_late_strategy_sim.py')), run_name='__main__')
    finally:
        DCMLanding.sample = original
        if out.exists():
            np.savez_compressed(out/'support_relative_diagnostics.npz',rows=np.asarray(records))
        if (out/'result.json').exists():
            p=out/'result.json';r=json.loads(p.read_text())
            r['experimental_feedback']=dict(name='forward_support_relative_second_swing',
                estimated_stance_foot_only=True,model_used=False,default_promoted=False,records=len(records))
            for source,data in sources.items():
                r['source_sha256'][str(source)]=hashlib.sha256(data).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(data)
            p.write_text(json.dumps(r,indent=2)+'\n')


if __name__ == '__main__':main()
