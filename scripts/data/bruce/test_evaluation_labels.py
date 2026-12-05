import json,tempfile,unittest
from pathlib import Path
import numpy as np
from evaluation_labels import classify_observed_guard,load_run_result


class GuardLabelChecks(unittest.TestCase):
    def fixture(self,folder,singular=True):
        run=folder/'run';run.mkdir();(run/'result.json').write_text(json.dumps(dict(outcome='software_error',success=False)))
        packet=np.zeros((11,31));packet[-1,0]=.021
        if singular:packet[-1,2:4]=np.pi/2
        np.savez(run/'trace.npz',sensor_packets=packet,physics=np.zeros((1,11)),state=np.zeros((10,11)),truth_robot_state=np.zeros((11,36)))
        log=folder/'run.log';log.write_text('native_sensor_estimator.py\nnative_to_urdf_state(q,dq)\nValueError: Hip Euler singularity margin')
        return run,log

    def test_observed_guard_label_preserves_original_and_is_not_a_success(self):
        with tempfile.TemporaryDirectory() as d:
            run,log=self.fixture(Path(d));original=(run/'result.json').read_bytes()
            self.assertTrue(classify_observed_guard(run,log))
            self.assertEqual(load_run_result(run)['outcome'],'observed_coordinate_guard')
            self.assertFalse(load_run_result(run)['success'])
            self.assertEqual((run/'result.json').read_bytes(),original)
            log.write_text('changed')
            with self.assertRaisesRegex(ValueError,'evidence changed'):load_run_result(run)

    def test_same_error_text_without_actual_sensor_guard_is_not_relabelled(self):
        with tempfile.TemporaryDirectory() as d:
            run,log=self.fixture(Path(d),False)
            self.assertFalse(classify_observed_guard(run,log))
            self.assertFalse((run/'evaluation_label.json').exists())

    def test_missing_dependency_is_always_a_software_error(self):
        with tempfile.TemporaryDirectory() as d:
            run,log=self.fixture(Path(d));log.write_text('ModuleNotFoundError: dependency')
            self.assertFalse(classify_observed_guard(run,log))


if __name__=='__main__':unittest.main()
