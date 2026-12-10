"""Contact-event forecasts and confidence-triggered parameter reconsideration.

Initial route selection uses the existing learned macro forecasts. Safe task
decision opportunities and all physical guards are inherited unchanged. This
first experiment never switches route while a foot is swinging.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import bruce_common_capture_model_sim as common
import bruce_step_worldmodel as w
import bruce_macro_route_model as macro
import bruce_route_envelope_v2 as envelope
from bruce_contact_event_model import EventRuntime, ContactMonitor

FINE_TIMES = {2: np.arange(1, 25, dtype='f4') * .04, 3: np.arange(1, 21, dtype='f4') * .16}
BASE = common.known.a.e.base
ORIGINAL_CLASS = BASE.StepSupervisor
ORIGINAL_SELECT = ORIGINAL_CLASS.select
ORIGINAL_CHOOSE = ORIGINAL_CLASS.choose
OPTIONS = None
ROUTE_RUNTIME = None
COUNTS = dict(model_calls=0, parameter_reuses=0, contact_events=0, decisions=0)


@contextmanager
def prediction_scope(schema, times):
    previous = w.SCHEMA, w.TIMES
    w.SCHEMA, w.TIMES = schema, times
    try:
        yield
    finally:
        w.SCHEMA, w.TIMES = previous


def should_replan(previous, signature, clock, mismatch, mode):
    if mode != 'event_gate':
        return True, 'all_safe_opportunities'
    if previous is None:
        return True, 'initial_option'
    if previous['signature'] != signature:
        return True, 'new_task_or_phase'
    if not previous['trusted']:
        return True, 'uncertain_event_forecast'
    if mismatch:
        return True, 'observed_event_prediction_mismatch'
    if clock >= previous['expires']:
        return True, 'forecast_horizon_exhausted'
    return False, 'retain_parameter_within_trusted_event_forecast'


def log(supervisor, **row):
    with (supervisor.out / 'contact_event_policy.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')


def observe_choose(self, tasks, est, state, clock):
    ORIGINAL_CHOOSE(self, tasks, est, state, clock)
    if not hasattr(self, 'contact_monitor'):
        self.contact_monitor = ContactMonitor(.04)
        self.contact_event_mismatch = False
        self.contact_event_index = 0
    now = float(self.clocks[-1])
    event = self.contact_monitor.observe(now, self.states[-1][23:25])
    previous = getattr(self, 'event_previous', None)
    if event is not None:
        COUNTS['contact_events'] += 1
        details = {}
        if previous is not None and self.contact_event_index < previous['event_count']:
            j = self.contact_event_index
            pred, margin = previous['prediction'][j], previous['margin'][j]
            delta_t = abs(now - previous['clock'] - pred[0])
            world_feet = pred[32:38].reshape(2, 3) + previous['origin']
            delta_foot = float(np.linalg.norm(world_feet - self.states[-1][31:37].reshape(2, 3), axis=-1).max())
            mismatch = delta_t > max(.08, float(margin[0])) or delta_foot > max(.02, float(np.linalg.norm(margin[32:38].reshape(2, 3), axis=-1).max()))
            self.contact_event_mismatch |= mismatch
            details = dict(time_residual_s=float(delta_t), foot_residual_m=delta_foot, mismatch=bool(mismatch))
            self.contact_event_index += 1
        log(self, type='observed_contact_event', **event, **details)
    # A missing predicted event is also a causal trigger; no future frame is read.
    if previous is not None and self.contact_event_index < previous['event_count']:
        j = self.contact_event_index
        if now > previous['clock'] + previous['prediction'][j, 0] + max(.08, float(previous['margin'][j, 0])):
            self.contact_event_mismatch = True


class FixedIndex:
    def __init__(self, value):
        self.value = value

    def integers(self, count):
        if not 0 <= self.value < count:
            raise ValueError('Retained option no longer in candidate bank')
        return self.value


def select(self, est, config, candidates, kind, route_height):
    method = self.config.step_method
    if method not in ('hierarchy', 'flat'):
        return ORIGINAL_SELECT(self, est, config, candidates, kind, route_height)
    remaining = kind == 'cross' and config.transfer == config.swing == config.middle == 0.
    # Remaining phases only have qualified short-prefix training. Do not score
    # hypothetical later contacts beyond their unknown next action boundary.
    event_count = 2 if remaining else 4
    signature = (kind, bool(remaining))
    now = float(est['time_stamp'][0]) - .6
    previous = getattr(self, 'event_previous', None)
    evaluate, reason = should_replan(previous, signature, now, getattr(self, 'contact_event_mismatch', False), OPTIONS.policy)
    COUNTS['decisions'] += 1
    if not evaluate:
        # Retain a parameter, not stale predicted state or world footholds.
        # The unchanged executor regenerates targets from current observations.
        old_rng = self.rng
        self.rng = FixedIndex(previous['selected'])
        self.config.step_method = 'collect'
        try:
            chosen = ORIGINAL_SELECT(self, est, config, candidates, kind, route_height)
        finally:
            self.rng = old_rng
            self.config.step_method = method
        row = self.rows[-1]
        row.update(method='parameter_reuse', actual_worldmodel_call=False)
        lines = (self.out / 'step_decisions.jsonl').read_text().splitlines()
        lines[-1] = json.dumps({k: v for k, v in row.items() if k not in ('context', 'proprio', 'pixels')})
        (self.out / 'step_decisions.jsonl').write_text('\n'.join(lines) + '\n')
        COUNTS['parameter_reuses'] += 1
        log(self, type='safe_opportunity', clock=now, evaluate=False, reason=reason, selected=chosen)
        return chosen

    original_forecast, original_score = self.runtime.forecast, self.runtime.score
    cache = {}
    if OPTIONS.policy != 'fixed':
        if not hasattr(self, 'event_runtime'):
            parent = dict(path=str(w.T / f'physical_hierarchy_worldmodels_v2/{method}/l{3 if method == "hierarchy" else 1}_seed42/last.pt'))
            parent['sha256'] = w.sha(Path(parent['path']))
            self.event_runtime = EventRuntime(OPTIONS.event_models, method, parent)

        def forecast(context, proprio, pixels, actions):
            predictions = original_forecast(context, proprio, pixels, actions)
            z = w.encode(self.runtime.parent, self.runtime.artifact, self.runtime.device, pixels, proprio, method)
            event = self.event_runtime.forecast(context, {l: z[l].cpu().numpy() for l in (2, 3)}, actions)
            cache.update(event=event, origin=common.known.a.e.margin.multi.anchors_from_est(est).mean(0))
            # Extra forecasts are retained by the base logger alongside raw inputs.
            predictions['contact_events'] = event
            return predictions

        def score(predictions, actions):
            scores, uncertainty = original_score(predictions, actions)
            return scores + self.event_runtime.score(predictions['contact_events'][..., :event_count, :]), uncertainty

        self.runtime.forecast, self.runtime.score = forecast, score
    started = time.perf_counter()
    try:
        with prediction_scope(common.SCHEMA, FINE_TIMES):
            chosen = ORIGINAL_SELECT(self, est, config, candidates, kind, route_height)
    finally:
        self.runtime.forecast, self.runtime.score = original_forecast, original_score
    wall = time.perf_counter() - started
    COUNTS['model_calls'] += 1
    trusted = False
    if cache:
        samples = cache['event'][:, chosen]
        prediction = samples.mean(0)
        margin = self.event_runtime.head['calibration'] + samples.std(0)
        # Fixed development thresholds, not probabilities of physical safety.
        valid = prediction[:event_count]
        valid_margin = margin[:event_count]
        trusted = bool(np.all(valid[:, 0] > 0) and np.all(np.diff(valid[:, 0]) > 0)
            and float(valid_margin[:, 0].max()) <= .25
            and float(np.linalg.norm(valid_margin[:, 32:38].reshape(event_count, 2, 3), axis=-1).max()) <= .04)
        self.event_previous = dict(signature=signature, clock=now, selected=chosen, trusted=trusted,
            prediction=prediction, margin=margin, event_count=event_count,
            origin=cache['origin'], expires=now + (.96 if remaining else 3.2))
        self.contact_event_index = 0
        self.contact_event_mismatch = False
    log(self, type='safe_opportunity', clock=now, evaluate=True, reason=reason, selected=chosen,
        event_forecast_used=bool(cache), event_count_scored=event_count if cache else 0,
        trusted=trusted, wall_s=wall, confidence_is_probability=False)
    return chosen


class ContactRouteTasks(common.executor.LateralCaptureBypass):
    def prepare(self, est, **kwargs):
        clock = float(est['time_stamp'][0]) - .6
        if clock < 2.7 - 1e-8:
            return
        if not hasattr(self, 'original_route'):
            supervisor = BASE.SUPERVISOR
            origin = common.known.a.e.margin.multi.anchors_from_est(est).mean(0)
            candidates = macro.actions(self.config, origin)
            context = BASE.relative(np.asarray(supervisor.states[-9:]), origin)
            arrays = dict(context=context, proprio=np.asarray(supervisor.proprio[-9:]),
                          pixels=np.asarray(supervisor.rgb[-9:]), actions=candidates, origin=origin)
            predictions = None
            scores = uncertainty = None
            requested = getattr(self.config, 'step_route', 'auto')
            begin = time.perf_counter()
            if requested != 'auto':
                selected = ['cross', 'bypass'].index(requested)
                source = 'forced_development_route'
            elif OPTIONS.method == 'rule':
                selected = int(self.config.height > .045)
                source = 'observed_height_rule'
            else:
                with prediction_scope(macro.SCHEMA, macro.TIMES):
                    predictions = ROUTE_RUNTIME.forecast(context, arrays['proprio'], arrays['pixels'], candidates)
                    scores, uncertainty = envelope.score(predictions, candidates)
                selected = int(np.argmin(scores))
                source = 'existing_frozen_macro_predictions_and_prefix_envelope'
            elapsed = time.perf_counter() - begin
            route = ['cross', 'bypass'][selected]
            self.config.step_route = route
            if predictions is not None:
                arrays.update({f'prediction_{k}': v for k, v in predictions.items()})
            np.savez_compressed(supervisor.out / 'macro_route_000.npz', **arrays)
            event = dict(clock=clock, last_observation_s=supervisor.clocks[-1], route=route,
                selected=selected, method=OPTIONS.method, selection=source, wall_s=elapsed,
                scores=None if scores is None else scores.tolist(),
                uncertainty=None if uncertainty is None else uncertainty.tolist(),
                route_locked_during_swing=True, macro_predictor_fitted_to_rule_micro=True,
                micro_distribution_shift_must_be_evaluated=OPTIONS.method != 'rule',
                future_observations_used=False, hidden_plant_parameters_used=False)
            (supervisor.out / 'macro_route_decisions.jsonl').write_text(json.dumps(event) + '\n')
        return super().prepare(est, **kwargs)


def main():
    global OPTIONS, ROUTE_RUNTIME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arguments', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--method', choices=('rule', 'hierarchy', 'flat'), required=True)
    parser.add_argument('--policy', choices=('fixed', 'event_always', 'event_gate'), required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--event-models', type=Path, required=True)
    parser.add_argument('--route-models', type=Path, required=True)
    parser.add_argument('--route-envelope', type=Path, required=True)
    OPTIONS = parser.parse_args()
    if OPTIONS.method != 'rule':
        with prediction_scope(macro.SCHEMA, macro.TIMES):
            ROUTE_RUNTIME = envelope.EnvelopeRuntime(OPTIONS.route_models, OPTIONS.method, OPTIONS.route_envelope)
    ORIGINAL_CLASS.select = select
    ORIGINAL_CLASS.choose = observe_choose
    common.known.ORIGINAL_RAW = select
    common.executor.LateralCaptureBypass = ContactRouteTasks
    sys.argv = [sys.argv[0], '--arguments', str(OPTIONS.arguments), '--out', str(OPTIONS.out),
                '--method', OPTIONS.method, '--models', str(OPTIONS.models)]
    try:
        common.main()
    finally:
        p = OPTIONS.out / 'result.json'
        if p.exists():
            d = relocate_recorded_paths(json.loads(p.read_text()))
            d['strategy'].update(contact_event_policy=OPTIONS.policy, contact_event_counts=COUNTS,
                learned_route_selection=OPTIONS.method != 'rule', fixed_time_futures_still_used=True,
                event_predictor_is_new_readout=True, full_top_down_latent_planner=False,
                contact_event_model=str(OPTIONS.event_models), controller_guards_unchanged=True,
                uncertainty_controls_safe_parameter_reconsideration_only=True)
            source = Path(__file__)
            d['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            (OPTIONS.out / 'source_snapshot' / source.name).write_bytes(source.read_bytes())
            p.write_text(json.dumps(d, indent=2) + '\n')


if __name__ == '__main__':
    main()
