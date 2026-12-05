"""Run a saved offline configuration without converting it into CLI flags."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import run_native_reference_sim as runner


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arguments',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();values=json.loads(a.arguments.read_text());values['out']=a.out
    for key in ('repo','fixture','sole_geometry','initial_native_angles','obstacle_spec','imu_replay',
                'hjepa_checkpoint','hjepa_experiment','hjepa_proposal','hjepa_outcome_probe'):
        if values.get(key) is not None:values[key]=Path(values[key])
    runner.main(SimpleNamespace(**values))


if __name__=='__main__':main()
