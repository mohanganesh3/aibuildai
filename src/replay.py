#!/usr/bin/env python3
"""replay.py: evaluate search policies OFFLINE against the measured matrix. Zero extra training.

  python src/replay.py --spec configs/grid_spec_spooky.yaml --n-sim 1000

Policies pick unseen cells one at a time; each pick is charged that cell's measured wall-clock.
Output: out/<task>_replay.csv  (policy, sim, step, cum_cost_s, best_logloss)
"""
import argparse, json, math
import numpy as np, pandas as pd, yaml
from pathlib import Path

def load(task):
    df = pd.read_csv(f"out/{task}_results.csv")
    g = df.groupby(["row", "col"]).agg(score=("cv_logloss", "mean"), cost=("wall_s", "mean")).reset_index()
    return g

def run_policy(name, g, priors, rng, gamma=1.0, c_puct=1.2):
    cells = list(g.itertuples(index=False)); n = len(cells)
    score = {(c.row, c.col): c.score for c in cells}; cost = {(c.row, c.col): c.cost for c in cells}
    # prior gain -> pseudo-value; lower logloss is better, so value = expected_gain_pct
    P = {}
    for c in cells:
        pr = priors.get(f"{c.row}__{c.col}", {"expected_gain_pct": 0.0, "expected_cost_s": 60.0})
        P[(c.row, c.col)] = max(pr["expected_gain_pct"], 0.01) / max(pr["expected_cost_s"], 1.0)
    Z = sum(P.values()); P = {k: v / Z for k, v in P.items()}
    seen, order = set(), []
    baseline = np.mean([score[(c.row, "D0_baseline")] for c in cells if c.col == "D0_baseline"])
    rewards = {}
    while len(seen) < n:
        unseen = [k for k in score if k not in seen]
        if name == "random":
            k = unseen[rng.integers(len(unseen))]
        elif name == "greedy_prior":
            k = max(unseen, key=lambda k: P[k])
        elif name in ("ucb1", "puct"):
            # arms = rows (which algorithm to advance); within an arm pick best-prior unseen col
            rows = sorted({r for r, _ in unseen})
            t = len(seen) + 1
            def arm_val(r):
                pulls = [v for (rr, _), v in rewards.items() if rr == r]
                mean = np.mean(pulls) if pulls else 0.0
                bonus = math.sqrt(2 * math.log(t) / (len(pulls) or 1)) if pulls else 1e9
                if name == "puct":
                    pri = sum(P[k] for k in unseen if k[0] == r)
                    bonus = c_puct * pri * math.sqrt(t) / (1 + len(pulls))
                    if not pulls: bonus += pri * 10          # optimistic prior init
                return mean + bonus
            r = max(rows, key=arm_val)
            cand = [k for k in unseen if k[0] == r]
            k = max(cand, key=lambda k: P[k])
        seen.add(k); order.append(k)
        rewards[k] = (baseline - score[k]) / max(cost[k], 1.0) * 100 * gamma  # gain per cost
    return order, score, cost

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True); ap.add_argument("--n-sim", type=int, default=1000)
    a = ap.parse_args()
    spec = yaml.safe_load(open(a.spec)); task = spec["task"]
    g = load(task)
    priors = json.loads(Path(f"out/{task}_priors.json").read_text()) if Path(f"out/{task}_priors.json").exists() else {}
    rows = []
    for pol in ["random", "greedy_prior", "ucb1", "puct"]:
        for sim in range(a.n_sim if pol == "random" else max(1, a.n_sim // 10)):
            rng = np.random.default_rng(sim)
            order, score, cost = run_policy(pol, g, priors, rng)
            cum, best = 0.0, np.inf
            for step, k in enumerate(order):
                cum += cost[k]; best = min(best, score[k])
                rows.append({"policy": pol, "sim": sim, "step": step + 1,
                             "cum_cost_s": round(cum, 1), "best_logloss": round(best, 5)})
    pd.DataFrame(rows).to_csv(f"out/{task}_replay.csv", index=False)
    print(f"replay written: out/{task}_replay.csv")

if __name__ == "__main__":
    main()
