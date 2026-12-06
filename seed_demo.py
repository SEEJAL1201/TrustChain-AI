import sys

import numpy as np

from trustchain.config import DB_PATH
from trustchain.service import TrustChain
from trustchain.simulate import EVAL_DATE, generate_case


def main(n=80, seed=11):
    tc = TrustChain(DB_PATH)
    tc.reset()
    rng = np.random.default_rng(seed)
    for i in range(n):
        case, truth = generate_case(rng, 10000 + i)
        trace = tc.decide(case, EVAL_DATE)
        if i < n - 6:
            faulty = truth["faulty_sources"] if truth["actual"] == "PROBLEM" else truth["noisy_sources"]
            tc.record_outcome(trace["trace_id"], truth["actual"], faulty if rng.random() < 0.7 else [])
    print(f"Seeded {n} decisions, {n - 6} with recorded outcomes, 6 pending")
    print("Ledger:", tc.ledger.verify())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 80)
