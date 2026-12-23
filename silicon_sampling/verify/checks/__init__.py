"""Further checks, one module per group of tables. Each module defines run(check, ci, J, C).

check(where, what, paper, value, nd) compares one printed number with its recomputed value at nd decimals.
ci(where, what, (estimate, low, high), values, nd) does the same for an estimate with its interval.
J(folder, file) and C(folder, file) read a JSON or CSV file from results/."""
import importlib
import pkgutil


def modules():
    found = sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name)
    return [importlib.import_module(f'{__name__}.{m.name}') for m in found]
