import unittest
import multiprocessing
import numpy as np
from private_estimate_exchange import PrivateEstimateExchange


def child_snapshot(exchange,result):
    item=exchange.get()
    result.send((item[0],item[2]['x'].tolist(),item[3]['joint_positions'].tolist()))
    result.close()


class ExchangeChecks(unittest.TestCase):
    def test_coherent_latest_snapshot_and_end(self):
        original=dict(position=np.array([1.,2.,3.]),matrix=np.eye(3))
        exchange=PrivateEstimateExchange(original)
        legs=dict(joint_positions=np.arange(10.),joint_velocities=np.arange(10.)+.5)
        exchange.put_nowait((4,None,original,legs,9.))
        original['position'][0]=99.
        sequence,state,estimate,copied_legs,arrival=exchange.get()
        self.assertEqual(sequence,4);self.assertIsNone(state);self.assertEqual(arrival,9.)
        np.testing.assert_equal(estimate['position'],[1,2,3])
        np.testing.assert_equal(copied_legs['joint_velocities'],legs['joint_velocities'])
        exchange.put_nowait((8,None,original,legs,10.))
        exchange.put(None)
        self.assertEqual(exchange.get()[0],8)
        self.assertIsNone(exchange.get())

    def test_bad_schema_and_nonfinite_are_rejected(self):
        exchange=PrivateEstimateExchange(dict(x=np.zeros(2)))
        legs=dict(joint_positions=np.zeros(10),joint_velocities=np.zeros(10))
        for invalid in (dict(x=np.zeros(3)),dict(y=np.zeros(2)),dict(x=np.array([0.,np.nan]))):
            with self.assertRaises(ValueError):exchange.put_nowait((0,None,invalid,legs,0.))

    def test_snapshot_crosses_process_boundary(self):
        context=multiprocessing.get_context('fork')
        exchange=PrivateEstimateExchange(dict(x=np.zeros(2)))
        parent,child=context.Pipe(duplex=False)
        worker=context.Process(target=child_snapshot,args=(exchange,child));worker.start()
        try:
            exchange.put_nowait((2,None,dict(x=np.array([7.,8.])),
                dict(joint_positions=np.arange(10.),joint_velocities=np.zeros(10)),1.))
            self.assertTrue(parent.poll(2.))
            self.assertEqual(parent.recv(),(2,[7.,8.],np.arange(10.).tolist()))
        finally:
            exchange.put(None);worker.join(timeout=2.)
            if worker.is_alive():worker.terminate();worker.join()
            parent.close();child.close()
        self.assertEqual(worker.exitcode,0)


if __name__=='__main__':unittest.main()
