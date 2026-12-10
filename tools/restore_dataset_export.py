"""Rebuild a pruned derived HDF5 export from preserved raw physics records.

Use a fresh --out file. This recreates dataset values and episode metadata,
not the original HDF5 container's byte layout or file checksum.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import json
from pathlib import Path
import sys
from project_paths import recorded_path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    recipe = relocate_recorded_paths(json.loads(recorded_path(args.recipe).read_text()))
    out = recorded_path(args.out).resolve()
    if not out.is_relative_to((ROOT.parent/'data').resolve()) or out.exists() or out.with_suffix('.json').exists():
        raise ValueError('Use a fresh output file under data/')
    import h5py
    import numpy as np
    sys.path.insert(0, str(ROOT/'control'))
    from export_native_crossing_hjepa import export
    runs = [recorded_path(ROOT/r) for r in recipe['raw_runs']]
    for run in runs:
        for name in ['result.json', 'trace.npz', 'causal_rgb.h5']:
            if not (run/name).is_file():
                raise FileNotFoundError(run/name)
    out.parent.mkdir(parents=True, exist_ok=True)
    export(runs, out, allowed_strategies=('cross', 'bypass'))
    with h5py.File(out, 'r+') as handle:
        for key, item in recipe['episode_datasets'].items():
            array = np.asarray(item['values'], dtype=item['dtype'])
            if key in handle:
                if not np.array_equal(handle[key][:], array):
                    raise ValueError(f'Episode order/data changed: {key};keep output for diagnosis')
            else:
                handle.create_dataset(key, data=array)
        for key, value in recipe['attributes'].items():
            handle.attrs[key] = value
        actual = {key: list(value.shape) for key, value in handle.items()
                  if isinstance(value, h5py.Dataset)}
        if actual != recipe['dataset_shapes']:
            raise ValueError('Restored schema differs;keep output for diagnosis')
    # The exporter creates a fresh card. Preserve its new hash and provenance,
    # and explicitly record the relationship to the old immutable report card.
    card_path = out.with_suffix('.json')
    card = relocate_recorded_paths(json.loads(card_path.read_text()))
    import hashlib
    checksum = hashlib.sha256()
    with out.open('rb') as source:
        for block in iter(lambda: source.read(4*1024**2), b''):
            checksum.update(block)
    card.update(sha256=checksum.hexdigest(), restored_from=str(args.recipe.resolve()),
                original_export=recipe['path'], original_sha256=recipe['sha256'],
                original_container_bytes_not_promised=True)
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'out': str(out), 'episodes': len(runs),
                      'schema_checked': True, 'original_bytes_not_promised': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
