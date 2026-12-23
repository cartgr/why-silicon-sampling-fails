"""Command line.

python -m silicon_sampling verify [--numbers-only]      level 1
python -m silicon_sampling analyse [experiment ...]     level 2
python -m silicon_sampling list                         the experiments and what the paper reports from each"""
import argparse
import importlib
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m silicon_sampling', description='Reproduce the results of "Why Silicon Sampling Fails".')
    commands = parser.add_subparsers(dest='command', required=True)
    verify = commands.add_parser('verify', help='check every number in the paper and rebuild its figures and tables from results/')
    verify.add_argument('--numbers-only', action='store_true', help='skip the figures and tables (no Matplotlib or LaTeX needed)')
    analyse = commands.add_parser('analyse', help='recompute the summary results from the statistics of each survey and compare them with results/')
    analyse.add_argument('experiments', nargs='*', help='experiments to run (default: all)')
    commands.add_parser('list', help='list the experiments and what the paper reports from each')
    args = parser.parse_args(argv)
    if args.command == 'verify':
        from .verify import run
        return run(figures=not args.numbers_only)
    from . import experiments
    if args.command == 'analyse':
        return experiments.run('analyse', args.experiments)
    analysed = experiments.names('analyse')
    for name in experiments.names():
        doc = (importlib.import_module(f'{experiments.__name__}.{name}').__doc__ or '').strip().split('\n')[0]
        print(f"{name:34s}{'analyse' if name in analysed else 'stored values':16s}{doc}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
