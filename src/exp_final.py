"""Final campaign: 7 instances x 30 fresh seeds (0-29), 63,000 evaluations per run.
Usage: python exp_final.py qiea | NSGA-II | SPEA2 | MOEA/D | RVEA"""
import sys
from exp_common import *

tuned = json.load(open(RESULTS / "rev_tuned.json"))
T = tuned["HQIEA"]
NOARGC = dict(rotation_boost_multiplier=1.0, mutation_boost_multiplier=1.0)
off = lambda d: {**d, "restart_patience": None}
QIEA_ARMS = {
    "HQIEA default": {}, "HQIEA default|none": off({}),
    "HQIEA default|accept": dict(restart_trigger="accept"),
    "HQIEA default|periodic": dict(restart_trigger="periodic"),
    "HQIEA default|no ARGC": NOARGC, "HQIEA default|none, no ARGC": {**off({}), **NOARGC},
    "HQIEA": T, "HQIEA|no ARGC": {**T, **NOARGC}, "HQIEA|none": off(T),
    # same loop, weights, neighborhoods, replacement, archive; only the variation differs
    "Perm default": dict(variation="perm"), "Perm default|none": off(dict(variation="perm")),
    "Perm": {**T, "variation": "perm"}, "Perm|none": off({**T, "variation": "perm"}),
}


def jobs_for(g):
    arms = ({k: ("QIEA", v) for k, v in QIEA_ARMS.items()} if g == "qiea"
            else {f"{g} default": (g, {}), g: (g, tuned[g])})
    # slowest instances first, for load balance
    return [(n, l, k, p, s, BUDGET) for n in ALL[::-1] for l, (k, p) in arms.items() for s in range(30)]


if __name__ == "__main__":
    for g in sys.argv[1:]:
        run_all(jobs_for(g), "rev_final_" + g.replace("/", ""))
