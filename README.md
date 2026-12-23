# Why Silicon Sampling Fails

Code and results for the paper "Why Silicon Sampling Fails" by Carter Blair and Milind Tambe.

In silicon sampling, a language model answers a survey many times, each time as a different simulated person. The
paper shows that these personas miss how a person's answers go together, and that asking the model for the statistic
directly works better.

## Quick start

You need Python 3.11.

```bash
pip install -r requirements.txt
python -m silicon_sampling verify
```

This recomputes the paper's numbers, figures and generated tables from the stored results and compares each one with
the paper. It runs 1,288 checks in about a minute. The figures need LaTeX, and `--numbers-only` skips them.

To rebuild the stored results from the statistics of each survey, which takes about 11 minutes:

```bash
python -m silicon_sampling analyse
```

## What is here

- `silicon_sampling/`: the analysis code
- `results/`: the aggregate results behind the paper
- [`REPRODUCING.md`](REPRODUCING.md): what each command does, what it cannot rebuild, and known caveats
- [`DATA.md`](DATA.md): where each survey comes from and its terms of use

The repository holds no respondent records and no model answers. The survey files stay with their producers.

## Licence

The code is under the MIT licence. The results are under CC BY 4.0, subject to the conditions of the survey sources
listed in `DATA.md`. The Canadian Election Study statistics are for non-commercial use only.

## Citation

```bibtex
@misc{blair2026silicon,
  title = {Why Silicon Sampling Fails},
  author = {Blair, Carter and Tambe, Milind},
  year = {2026},
  note = {Preprint}
}
```
