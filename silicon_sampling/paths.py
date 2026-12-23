"""Where things are. Each location can be moved with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _location(variable, default):
    return Path(os.environ.get(variable, ROOT / default))


RESULTS = _location('SILICON_RESULTS', 'results')                 # summary results, one folder per experiment
PER_SURVEY = RESULTS / 'per_survey'                               # statistics of each survey, the input of level 2
OUTPUT = _location('SILICON_OUTPUT', 'output')                    # everything the commands write
