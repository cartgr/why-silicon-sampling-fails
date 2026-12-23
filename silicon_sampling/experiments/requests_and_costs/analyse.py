"""Level 2. From the requests and dollars of each kind of request to the cost table (Table 10).

Reads requests_and_dollars.json: for each model the charged requests and the dollars of the 200 personas on the ten
surveys and of the three kinds of direct request, summed over the ten surveys. Writes table_part3.csv, one row per
model:

personas_requests, personas_usd                  the 200 personas per survey
shares_relationships_requests, ..._usd           direct estimates of answer shares and relationships (one request each)
regression_requests, regression_usd              direct estimates of regression effects
groups_requests, groups_usd                      direct estimates of the outcome distributions of demographic groups
direct_all_requests, direct_all_usd              the three kinds of direct request together
personas_over_direct_usd                         cost of the personas divided by the cost of all direct estimates

Table 10 prints the persona and the direct totals and the ratio."""
import json

from ... import paths

NAME = 'requests_and_costs'
FILES = ['table_part3.csv']
MODELS = ('luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus')
LABEL = {'luna': 'Luna', 'sol': 'Sol', 'astra': 'Astra', 'haiku': 'Haiku', 'sonnet': 'Sonnet', 'opus': 'Opus'}
DIRECT = ('answer_shares_and_relationships', 'regression_effects', 'group_differences')
HEADER = ('model,personas_requests,personas_usd,shares_relationships_requests,shares_relationships_usd,'
          'regression_requests,regression_usd,groups_requests,groups_usd,direct_all_requests,direct_all_usd,'
          'personas_over_direct_usd')


def main():
    cost = json.loads((paths.PER_SURVEY / NAME / 'requests_and_dollars.json').read_text())
    rows = [HEADER]
    for m in MODELS:
        personas, direct = cost['personas'][m], cost['direct'][m]
        usd = sum(direct[k]['usd'] for k in DIRECT)
        requests = sum(direct[k]['requests_charged'] for k in DIRECT)
        shares, regression, groups = (direct[k] for k in DIRECT)
        rows.append(f"{LABEL[m]},{personas['requests_charged']},{personas['usd']:.4f},"
                    f"{shares['requests_charged']},{shares['usd']:.4f},"
                    f"{regression['requests_charged']},{regression['usd']:.4f},"
                    f"{groups['requests_charged']},{groups['usd']:.4f},"
                    f"{requests},{usd:.4f},{personas['usd'] / usd:.3f}")
    out = paths.OUTPUT / 'results' / NAME
    out.mkdir(parents=True, exist_ok=True)
    (out / 'table_part3.csv').write_text('\n'.join(rows) + '\n')
