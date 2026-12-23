"""Level 1. Check the numbers in the paper and rebuild its figures and generated tables from the summary results."""
from pathlib import Path

from .. import paths

TABLES = ('fig_equiv_errors', 'tab_parts', 'tab_populations_full', 'tab_random')


def compare_tables():
    """Compare each rebuilt table with the copy the paper includes. Returns 0 if all are identical."""
    figs = Path(__file__).parent / 'tables_in_paper'
    status = 0
    for name in TABLES:
        same = (paths.OUTPUT / 'figures' / f'{name}.tex').read_bytes() == (figs / f'{name}.tex').read_bytes()
        print(f"{'identical to the paper' if same else 'DIFFERS from the paper'}: {name}.tex")
        status |= not same
    return int(status)


def run(figures=True):
    from . import numbers
    status = numbers.main()
    if figures:
        from . import figures as build      # needs Matplotlib and a LaTeX installation
        build.main()
        status |= compare_tables()
    return status
