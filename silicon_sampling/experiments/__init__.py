"""The experiments, one folder each. The folder describes the experiment and holds its analysis.

analyse.py   level 2. Statistics of each survey to summary results. Writes output/results/<name>/.

analyse.py defines main() and FILES, the files main() writes. After it has run, its files are compared with the
copies distributed in results/. An experiment without analyse.py has stored summary results only."""
import csv
import importlib
import importlib.util
import json
import math
import pkgutil

from .. import paths

TOLERANCE = 1e-9
STEPS = {'analyse': ('results', lambda name: paths.RESULTS / name)}


def names(step=None):
    """Experiments in alphabetical order. With a step, only those that have it."""
    found = sorted(m.name for m in pkgutil.iter_modules(__path__) if m.ispkg)
    if step is None:
        return found
    return [n for n in found if importlib.util.find_spec(f'{__name__}.{n}.{step}') is not None]


def _as_number(value):
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _walk(a, b, where, out):
    """Walk two parsed files together. Record structural differences and the largest relative difference between numbers."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out['structure'].append(f'{where}: keys differ')
            return
        for key in a:
            _walk(a[key], b[key], f'{where}/{key}', out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out['structure'].append(f'{where}: lengths differ')
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f'{where}/{i}', out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        x, y = float(a), float(b)
        if math.isnan(x) and math.isnan(y):
            return
        d = abs(x - y) / max(1.0, abs(x), abs(y))
        if not d <= out['max']:
            out['max'], out['at'] = d, where
    else:
        x, y = _as_number(a), _as_number(b)
        if x is not None and y is not None:
            _walk(x, y, where, out)
        elif a != b:
            out['structure'].append(f'{where}: {a!r} against {b!r}')


def _arrays(a, b, where, out):
    """Compare two NumPy arrays: shape, type, missing values in the same places, largest relative difference."""
    import numpy as np
    if a.shape != b.shape or a.dtype != b.dtype:
        out['structure'].append(f'{where}: {a.dtype}{a.shape} against {b.dtype}{b.shape}')
    elif a.dtype.kind not in 'fc':
        if not np.array_equal(a, b):
            out['structure'].append(f'{where}: values differ')
    elif not np.array_equal(np.isnan(a), np.isnan(b)):
        out['structure'].append(f'{where}: missing values in different places')
    elif a.size:
        with np.errstate(invalid='ignore'):
            d = np.abs(a - b) / np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
        d = np.where(a == b, 0.0, d)                      # equal infinities
        worst = float(np.nanmax(d)) if not np.all(np.isnan(d)) else 0.0
        if not worst <= out['max']:
            out['max'], out['at'] = worst, where


def _compare_files(new, ref, where, out):
    if new.suffix == '.json':
        _walk(json.loads(new.read_text()), json.loads(ref.read_text()), where, out)
    elif new.suffix == '.csv':
        with new.open() as f, ref.open() as g:
            _walk(list(csv.DictReader(f)), list(csv.DictReader(g)), where, out)
    elif new.suffix in ('.npz', '.npy'):
        import numpy as np
        a, b = np.load(new, allow_pickle=False), np.load(ref, allow_pickle=False)
        if new.suffix == '.npy':
            _arrays(a, b, where, out)
        elif set(a.files) != set(b.files):
            out['structure'].append(f'{where}: arrays differ')
        else:
            for key in a.files:
                _arrays(a[key], b[key], f'{where}/{key}', out)
    elif new.read_bytes() != ref.read_bytes():
        out['structure'].append(f'{where}: contents differ')


def compare(name, files, step='analyse'):
    """Compare the files a step wrote with the copies in results/. Returns 0 if they agree within TOLERANCE."""
    folder, reference = STEPS[step]
    status = 0
    for file in files:
        new, ref = paths.OUTPUT / folder / name / file, reference(name) / file
        out = {'max': 0.0, 'at': '', 'structure': []}
        if not new.is_file() or not ref.is_file():
            out['structure'].append(f"{file}: missing {'from the output' if not new.is_file() else 'from results/'}")
        else:
            _compare_files(new, ref, file, out)
        ok = not out['structure'] and out['max'] <= TOLERANCE
        if ok and out['max'] == 0:
            note = 'identical'
        else:
            note = f"largest relative difference {out['max']:.1e}" + (f" at {out['at']}" if out['at'] else '')
        print(f"{'agrees' if ok else 'DIFFERS'}: {name}/{file} ({note})" + ''.join(f'\n    {s}' for s in out['structure'][:5]))
        status |= not ok
    return int(status)


def run(step, selected=None):
    """Run one step for the selected experiments (default: all that have it) and compare what it wrote."""
    status = 0
    for name in selected or names(step):
        module = importlib.import_module(f'{__name__}.{name}.{step}')
        module.main()
        status |= compare(name, module.FILES, step)
    return status
