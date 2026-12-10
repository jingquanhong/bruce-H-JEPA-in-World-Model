"""Audit known feedback options before extending causal prediction targets."""
import numpy as np

CONTRACT = 'fixed_capture_parameter_feedback_v1'
FAMILY = 'common_start_captured_skills_v1'
KNOWN_FAMILIES={'parameterized_compact_cross_v3':'known_feedback_skill24_remaining_v4','clearance_feedback_options_v1':'clearance_feedback24_remaining_v9','common_stance_posture_transition_v1':'posture_transition_feedback24_v10','lateral_crouch_forward_capture_v1':'lateral_crouch_capture_feedback24_v11',FAMILY:'common_start_capture_feedback24_v12'}
SCHEMA = 'common_start_capture_feedback24_v12'


def semantic_boundaries(events, actions, result):
    """True means an unknown new high-level choice, including all legacy events.

Only the fixed-parameter expert's declared internal sensor feedback may be
included in an earlier future. A learned reconsideration always remains a
boundary, even if it happened to select the same parameter this time.
    """
    boundaries = [True] * len(events)
    option = None
    for i, (event, action) in enumerate(zip(events, actions)):
        declared = event.get('feedback_skill_contract') == CONTRACT
        internal = event.get('internal_feedback_fixed_parameter') is True
        if not declared:
            if internal or event.get('semantic_action_change') is False:
                raise ValueError('Unrecognized contract cannot suppress an action boundary')
            option = None
            continue
        if result['strategy'].get('candidate_family') not in KNOWN_FAMILIES:
            raise ValueError('Feedback contract/executor mismatch')
        if event.get('schema') != KNOWN_FAMILIES[result['strategy']['candidate_family']] or action.shape != (24,) or action[22] != (9 if result['strategy']['candidate_family'] in ('common_stance_posture_transition_v1','lateral_crouch_forward_capture_v1',FAMILY) else 2) or action[15] != 1:
            raise ValueError('Feedback contract/action profile mismatch')
        margin = float(action[12])
        if not any(abs(margin - m) < 1e-6 for m in (.035, .045, .055)):
            raise ValueError('Undeclared skill parameter')
        if internal:
            if option is None or event.get('method') not in ('rule', 'collect'):
                raise ValueError('Internal feedback lacks a known expert option')
            if event.get('semantic_action_change') is not False:
                raise ValueError('Conflicting action-boundary annotation')
            if abs(margin - option) > 1e-6 or abs(event.get('known_option_margin_m', -1) - option) > 1e-6:
                raise ValueError('Changed parameter is an unknown high-level action')
            if not np.allclose(action[7:10], 0., atol=1e-8) or not .25 <= action[10] <= .4 + 1e-6:
                raise ValueError('Remaining feedback action has invalid phase timing')
            if event.get('decision_type') != 'remaining_cross_capture':
                raise ValueError('Unrecognized internal feedback stage')
            boundaries[i] = False
        else:
            if event.get('semantic_action_change') is not True:
                raise ValueError('New option must remain a semantic boundary')
            if abs(event.get('known_option_margin_m', margin) - margin) > 1e-6:
                raise ValueError('Initial action/known parameter disagreement')
            option = margin
    return boundaries


def next_unknown_clock(index, events, boundaries, last_clock):
    return next((e['clock'] for e, unknown in zip(events[index + 1:], boundaries[index + 1:]) if unknown),
                float(last_clock) + .001)


def normalize_actions(actions,event,arguments):
    """Expose a controller setting already known before the initial decision.

No recorded sensor, outcome, or future motor request is changed. The original
raw NPZ remains immutable. Earlier profile2 initial descriptors carried an
unused nominal forward margin; actual feedback used the archived custom one.
    """
    values=np.asarray(actions,dtype=np.float32).copy()
    # Profile8 and9 execute the same measured post-crouch capture law.
    # This version alias changes only the descriptor, never observations.
    values[values[:,22]==8,22]=9.
    initial=np.isin(values[:,22],[2,9])&(values[:,15]>.5)&np.any(values[:,7:10]!=0,axis=1)
    if initial.any():values[initial,13]=float(arguments.get('cross_forward_capture_margin',.005))
    return values
