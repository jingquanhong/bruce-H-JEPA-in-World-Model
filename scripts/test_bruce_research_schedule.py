"""Regression for the real 80ms/160ms scheduling failure, without physics."""
import sys,json,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts/data/bruce'),str(ROOT/'scripts')]
from hjepa_predictive_feedback import lift_selection_due


def test_all_phase_offsets_get_a_prelift_selection():
    # Scheduler phase need not align with the contact boundary. Every sampled
    # offset must get a choice before the 6ms actuator look-ahead enters swing.
    for interval in (.08,.16):
        for offset in np.linspace(0,interval,41,endpoint=False):
            clock=np.arange(.8+offset,1.03,interval)
            valid=[x for x in clock if lift_selection_due(x,1.,interval,6.)]
            assert valid and min(valid)<=.993
    assert lift_selection_due(.92,1.,.08,6.)
    assert not lift_selection_due(.99999999,1.,.08,6.)
    assert not lift_selection_due(.92,1.,.08,6.,selected=True)


def test_proposal_shortlist_can_be_saved_as_json():
    from hjepa_proposal import ProposalRanker
    path=ROOT/'output/bruce_hjepa_thesis_20261204/models/proposal/proposal.pt'
    ranker=ProposalRanker(path)
    parameters=[dict(clearance=None,bias=[x,y]) for x,y in itertools.product((-.02,0.,.02),repeat=2)]
    chosen,score=ranker.shortlist(np.zeros(35),.92,dict(near=.08,depth=.05,height=.04,width=.5),parameters,np.zeros(2))
    json.dumps(dict(shortlist=chosen,score=score))
    assert 4 in chosen and len(set(chosen))==len(chosen)
