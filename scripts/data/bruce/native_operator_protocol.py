"""Operator stage requests; contact switches do not establish weight bearing."""
import json,time
from native_crossing_runtime import atomic


def request_ground(folder,state,feet_loaded,now=None):
    if not feet_loaded:raise RuntimeError('Confirm feet carry the body weight with --feet-loaded; support must only arrest a fall')
    if state['phase']!='await_ground':raise RuntimeError('Initialization is not awaiting ground')
    atomic(folder/'operator-load-confirmation.json',dict(monotonic=time.monotonic() if now is None else now,
        feet_loaded_operator_confirmed=True,load_measured_by_robot=False,support='fall_arrest_only'))
    (folder/'operator-ready').touch()


def request_cross(folder,state,feet_loaded,now=None):
    if not feet_loaded:raise RuntimeError('Crossing requires --feet-loaded; continuous body support invalidates the free-body controller')
    now=time.monotonic() if now is None else now
    if (folder/'cross-request.json').exists():raise RuntimeError('This session already has a crossing request')
    p=folder/'crossing-state.json'
    if not p.exists():raise RuntimeError('Balance is not ready')
    balance=json.loads(p.read_text())
    if state['phase']!='balanced_ready' or balance['stage']!='balanced_ready' or not balance['stable_before']:
        raise RuntimeError('Wait for balanced_ready before crossing')
    if not 0<=now-balance['monotonic']<.15:raise RuntimeError('Balance status is stale')
    atomic(folder/'cross-request.json',dict(monotonic=now,feet_loaded_operator_confirmed=True,load_measured_by_robot=False))
    (folder/'prepare-crossing').touch();(folder/'cross-once').touch()
