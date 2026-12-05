"""Check matched-parent ranking and reproducible readout reuse, without a model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,json,unittest
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_fit_option_outcome as trainer


class ReadoutChecks(unittest.TestCase):
    def test_mixed_objective_preserves_action_preference_and_reuses_exact_fit(self):
        quality=np.array([0.,1.,-1.,.5]);x=np.c_[np.repeat([0.,1.],4),np.tile(quality,2)]
        y=np.tile([0,1,0,1],2);vx=np.c_[np.full(4,2.),quality];vy=np.array([0,1,0,1])
        train=[dict(group='mujoco_h.03_s17001'),dict(group='mujoco_h.03_s17002')];val=[dict(group='mujoco_h.03_s18001')]
        with TemporaryDirectory() as d:
            root=Path(d);checkpoint=root/'last.pt';checkpoint.write_bytes(b'only hashed; model loading is mocked')
            (root/'data_audit.json').write_text('{}');out=root/'outcome'
            with patch.object(trainer.b,'load_checkpoint',return_value=(None,None,None,'cpu',None)),\
                 patch.object(trainer,'examples',side_effect=[(x,y,train),(vx,vy,val)]):
                trainer.fit(checkpoint,root,out,None,'mixed_pairwise')
            artifact=torch.load(out/'outcome_probe.pt',map_location='cpu',weights_only=False)
            report=json.loads((out/'report.json').read_text())
            self.assertEqual(artifact['objective'],'mixed_pairwise');self.assertEqual(report['training_pairwise_comparisons'],8)
            self.assertEqual(report['selected']['validation_top1_physical_successes'],1)
            self.assertGreater(artifact['coefficient'][1],0.)
            before=trainer.b.digest(out/'outcome_probe.pt')
            with patch.object(trainer.b,'load_checkpoint',side_effect=AssertionError('Must reuse identical fitted artifact')):
                trainer.fit(checkpoint,root,out,None,'mixed_pairwise')
            self.assertEqual(trainer.b.digest(out/'outcome_probe.pt'),before)


if __name__=='__main__':unittest.main()
