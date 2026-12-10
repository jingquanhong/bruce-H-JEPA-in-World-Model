"""Separate source, weights, training records, simulation results and logs."""
from pathlib import Path
import os
import shutil

CACHE_NAMES = {'train.pt', 'val.pt', 'auxiliary.pt', 'train_cache.pt',
               'val_cache.pt', 'train_latent_cache.pt', 'val_latent_cache.pt',
               'hierarchy_events.pt', 'flat_events.pt', 'matched_L1_development_rows.pt'}


def project_roots():
    code = Path(__file__).resolve().parents[1]
    return code, code.parent/'data', code.parent/'logs'


def result_relative(path):
    code, _, _ = project_roots()
    path = Path(path).resolve()
    results = code.parent/'results'
    relative = path.relative_to(results)
    return Path(*relative.parts[1:]) if relative.parts[0] == 'experiments' else relative


def model_metadata_links(folder):
    """Keep inference cards accessible next to weights without copying reports."""
    code, _, _ = project_roots()
    folder = Path(folder).resolve()
    relative = result_relative(folder)
    model_folder = code.parent/'models'/relative
    if not model_folder.exists():
        return
    for original in folder.iterdir():
        if original.is_file() and original.suffix in {'.json', '.yaml', '.yml', '.md'}:
            target = model_folder/original.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(os.path.relpath(original, target.parent))


def archive_run_logs(run):
    """Finalize a completed run; retain compatibility links to moved artifacts."""
    code, data, logs = project_roots()
    run = Path(run).resolve()
    results = code.parent/'results'
    if not run.is_relative_to(results) or not run.exists():
        return []
    moved = []
    weight_parents = set()
    for source in list(run.rglob('*')):
        if source.is_symlink() or not source.is_file():
            continue
        relative = result_relative(source)
        if source.suffix in {'.log', '.jsonl'}:
            target = logs/'experiments'/relative
        elif source.suffix == '.py':
            target = code/'source_snapshots'/relative
        elif source.suffix in {'.h5', '.hdf5'}:
            target = data/'raw'/relative
        elif source.suffix in {'.pt', '.pth', '.ckpt', '.safetensors', '.onnx'}:
            is_cache = source.name in CACHE_NAMES or 'cache' in source.stem
            target = data/'training'/relative if is_cache else code.parent/'models'/relative
            if not is_cache:
                weight_parents.update([source.parent, *source.parent.parents])
        else:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        shutil.move(str(source), target)
        source.symlink_to(os.path.relpath(target, source.parent))
        moved.append(str(target))
    for folder in weight_parents:
        if folder.is_relative_to(run):
            model_metadata_links(folder)
    return moved
