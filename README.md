# Why Silicon Sampling Fails

Code and results for the paper "Why Silicon Sampling Fails" by Carter Blair and Milind Tambe. The results can be reproduced at two levels of effort, and each level starts from the
output of the one below it.

| Level | Command | Starts from | Produces | Time |
|---|---|---|---|---|
| 1. Verify | `python -m silicon_sampling verify` | Summary results in `results/<experiment>/` | A check of every printed number, the three figures and the generated tables | 1 minute |
| 2. Analyse | `python -m silicon_sampling analyse` | Statistics of each survey in `results/per_survey/<experiment>/` | The summary results, compared with the stored ones | 11 minutes on one core |

## Install

Python 3.11 with NumPy, SciPy and Matplotlib at the versions in `requirements.txt`. The figures also need a LaTeX
installation.

```bash
pip install -r requirements.txt
```

## Level 1. Verify the paper from the summary results

```bash
python -m silicon_sampling verify                  # numbers, figures and generated tables
python -m silicon_sampling verify --numbers-only   # numbers only, needs neither Matplotlib nor LaTeX
```

The command recomputes each number that the paper prints from the summary results, rounds it as the paper does and
compares it with the printed value. It covers the 24 tables and the numbers in the text and figures, 1,288 checks in
all. Nine respondent counts in the table of surveys are the only cells without a stored source. The report is
written to `output/numbers_report.md`. The figures and the four generated tables are written to `output/figures/`,
and each table is compared with the copy printed in the paper.

## Level 2. Rebuild the summary results

```bash
python -m silicon_sampling analyse                     # every experiment
python -m silicon_sampling analyse main_comparison     # one experiment
python -m silicon_sampling list                        # the experiments and what the paper reports from each
```

Each experiment reads the statistics stored for every survey, such as answer shares, relationship strengths and
regression effects of each population. It then pools them over surveys, resamples surveys for the intervals and writes
its summary results to `output/results/<experiment>/`. The command ends by comparing every value it wrote with the
stored summary results and reports any difference. All random draws use fixed seeds, so the comparison is exact.

## What the release holds

| Folder | Contents |
|---|---|
| `silicon_sampling/experiments/<experiment>/` | The analysis of one experiment, with a description of the experiment at the top |
| `silicon_sampling/verify/` | The checks of level 1 and the code for the figures and generated tables |
| `results/<experiment>/` | Summary results, the numbers behind the paper |
| `results/per_survey/<experiment>/` | Statistics of each survey, the input of level 2 |
| `output/` | Written by the commands |
| `DATA.md` | Where each survey comes from, its terms of use and the credits its producers ask for |

The release holds no respondent records, no respondent profiles and no answers produced by language models. The survey
files remain with their producers under the terms listed in `DATA.md`.

## Numbers that level 2 does not rebuild

A few summary results depend on records of single respondents or on single model answers, which the release does not
hold. They are kept as stored values and level 1 checks the paper against them.

| Stored values | Paper |
|---|---|
| `results/worked_example/` | Figure 1 and the table of the worked example for six models |
| `results/new_student_survey/` | The table for the new survey of students |
| `results/postcutoff_new_questions/` | Questions and outcomes first asked after training |
| `results/direct_estimates_as_samples/`, `results/direct_estimate_agreement/` | Direct estimates drawn as samples, and whether separate requests agree |
| `results/four_statistics/accuracy_open_models.json` | The three open models in the table of rank correlations |
| `results/magnitudes_and_signs/direct_group_differences.csv` | Group differences of the direct estimates |
| `results/real_answers_supplied/stored_values.json`, `table_stored.csv` | Intervals and real-sample rows for personas given real answers |
| `results/group_requests/entropy_stored.json` | Entropy within groups for several personas per request |
| `results/item_counts/questionnaires.json` | The number of questions of each survey |

## Checks in the original runs that did not meet their threshold

The runs behind the table on training included checks that two reads of the same model agree. The checks below missed
their threshold, and the reads were kept as they were.

| Check | Result | Where it matters |
|---|---|---|
| A trained model read by the inference engine and by the training code, 180 reads, same most likely answer in at least 98 percent | 96 percent for the run on instructions and then preference pairs, 97 percent for one of the two runs on preference pairs alone. No probability differed by more than .07 | Two rows of the table on training. The paper states this under "Training details" |
| The same check for checkpoints before the last training step | Missed for four checkpoints, at 500 or 1,000 steps | Only values by training step, which the paper does not report |
| The base model read by the engine that loads adapters against an earlier read, 200 cases, same sampled answer in at least 99 percent | 96 percent, with the same most likely answer in every case | As planned for this case, the row of the base model uses the read by that engine |
| A second read of 1,480 persona answers of the model trained with the logarithmic score, median difference in log probability at most .02 | .029, with the same most likely answer in 96 percent | The direct estimates and personas of the trained models |

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The files under `results/` are released under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), subject to the conditions that the survey sources attach to them.
`DATA.md` lists these conditions under "Limits on reuse". In particular, the statistics computed from the Canadian
Election Study 2021 are open to non-commercial use only.

```bibtex
@misc{blair2026silicon,
  title = {Why Silicon Sampling Fails},
  author = {Blair, Carter and Tambe, Milind},
  year = {2026},
  note = {Preprint}
}
```
