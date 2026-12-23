"""The paragraph "Selecting predictors and drawing samples" of the appendix: real samples drawn
from the half of the pool that chose the predictors against samples drawn from the other half."""


def run(check, ci, J, C):
    PS = {r['n']: r for r in J('predictor_selection', 'results.json')['rows']}
    check('App. C', 'predictor selection: real samples of 200 from the half that chose the predictors', 13.9,
          PS[200]['A'])
    check('App. C', 'predictor selection: real samples of 200 from the other half', 13.9, PS[200]['B'])
    sizes = [n for n in PS if 40 <= n <= 325]
    check('App. C', 'predictor selection: sizes from 40 to 325 with a difference of .3 points or more (count)', 0,
          sum(abs(PS[n]['diff']) >= .3 for n in sizes), 0)
    check('App. C', 'predictor selection: sizes from 40 to 325 whose interval excludes zero (count)', 0,
          sum(not PS[n]['lo'] < 0 < PS[n]['hi'] for n in sizes), 0)
