"""Opt-in task launcher; private matching compute libs, no global driver change."""
import os,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv)<2:raise SystemExit('Usage: python3 simulation/bruce_gpu_exec.py PYTHON SCRIPT [ARGS...]')
    version=Path('/proc/driver/nvidia/version');text=version.read_text() if version.exists() else ''
    match=re.search(r'Kernel Module\s+(\d+\.\d+\.\d+)',text)
    env=dict(os.environ)
    env['PYTHONPATH']=str(ROOT)+(':'+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    private=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204/runtime/nvidia_580178/compute_lib'
    if match and match.group(1)=='580.178.04' and (private/'libcuda.so.1').exists():
        previous=env.get('LD_LIBRARY_PATH','');env['LD_LIBRARY_PATH']=str(private)+(':'+previous if previous else '')
    # A reboot may load the newly installed196 driver; then leave library
    # selection to the system instead of forcing the old private178 library.
    os.execvpe(sys.argv[1],sys.argv[1:],env)


if __name__=='__main__':main()
