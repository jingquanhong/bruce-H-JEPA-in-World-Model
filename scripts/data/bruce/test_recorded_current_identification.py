"""Validate timing identification with synthetic, known-lag archived packets."""
import unittest,json,tempfile,contextlib,io
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.signal import lfilter
from identify_recorded_current_response import main


class RecordedResponseChecks(unittest.TestCase):
    def test_known_timing_is_recovered_and_holdout_prefers_correct_current_loop(self):
        root=Path(__file__).resolve().parents[3]
        schema=json.loads((root/'output/bruce_repair_20261129/hardware/step-20261129-022239/motor-exchanges-schema.json').read_text())
        dtype=np.dtype([tuple(x[:2])+((tuple(x[2]),) if len(x)>2 else ()) for x in schema['dtype']])
        with tempfile.TemporaryDirectory() as tmp:
            episode=Path(tmp)/'input';episode.mkdir();out=Path(tmp)/'output'
            ct=100.+np.arange(3000)*.002;rt=100.+np.arange(6000)*.001
            k=np.arange(10)[None,:];freq=6.+k
            q=.2+.02*np.sin((rt[:,None]-100.)*2*np.pi*.5+k)
            v=.02*2*np.pi*.5*np.cos((rt[:,None]-100.)*2*np.pi*.5+k)
            ff=.4*np.sin((ct[:,None]-100.)*2*np.pi*freq)+.2*np.sin((ct[:,None]-100.)*2*np.pi*29.)
            goal=.21+.01*np.sin((ct[:,None]-100.)*2*np.pi*.7+k)
            drive=np.c_[ff,goal,np.zeros((len(ct),10))]
            index=np.maximum(0,np.searchsorted(ct,rt-.002,side='right')-1);u=drive[index]
            request=u[:,:10]+3.5*(u[:,10:20]-q)+.35*(u[:,20:]-v)
            measured=lfilter([.5],[1.,-.5],request,axis=0,zi=(.5*request[0])[None,:])[0]
            a=np.zeros(len(rt),dtype=dtype)
            a['read_begin_monotonic_ns']=np.rint((rt-.00025)*1e9).astype(np.int64)
            a['read_end_monotonic_ns']=np.rint((rt+.00025)*1e9).astype(np.int64)
            a['position_rad']=q;a['velocity_rad_s']=v;a['iq_A']=measured/.35;a['valid']=1;a['status']=128
            (episode/'motor-exchanges.bin').write_bytes(a.tobytes()+b'x')
            (episode/'motor-exchanges-schema.json').write_text(json.dumps(schema))
            (episode/'cross-start.json').write_text(json.dumps({'monotonic':104.}))
            (episode/'actual-motor-commands.jsonl').write_text(''.join(json.dumps(dict(monotonic=float(t),raw_motor_request=x.tolist()))+'\n' for t,x in zip(ct,drive)))
            with contextlib.redirect_stdout(io.StringIO()):main(SimpleNamespace(episode=episode,out=out))
            report=json.loads((out/'current_response_identification.json').read_text());fit=report['selected_by_standing_only']
            self.assertAlmostEqual(fit['command_lag_ms'],2.,delta=.5)
            self.assertAlmostEqual(fit['current_response_tau_ms'],1.,delta=.5)
            self.assertGreater(report['held_out_error_ratio_10ms_to_selected'],3.)
            self.assertFalse(report['hardware_actuated'])


if __name__=='__main__':unittest.main()
