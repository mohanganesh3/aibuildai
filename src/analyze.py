#!/usr/bin/env python3
"""analyze.py: the four measurements, one figure.

  python src/analyze.py --spec configs/grid_spec_spooky.yaml

Panel A  additivity: R^2 of E(a,D) ~ mu + alpha_a + beta_D, residual (interaction) heatmap
Panel B  exchange rate: anchor data-deltas vs each row's data-deltas, per-row Pearson rho
Panel C  ensemble dividend: blend across data states vs across seeds (same budget)
Panel D  replay: best-found logloss vs cumulative cost, per policy
Prints a summary block you can paste into the results email.
"""
import argparse, itertools, json
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.metrics import log_loss

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); a = ap.parse_args()
    spec = yaml.safe_load(open(a.spec)); task = spec["task"]
    df = pd.read_csv(f"out/{task}_results.csv")
    M = df.groupby(["row", "col"])["cv_logloss"].mean().unstack()      # rows x cols matrix
    rows, cols = list(M.index), list(M.columns)

    # A: additive fit
    mu = M.values.mean(); alpha = M.mean(1) - mu; beta = M.mean(0) - mu
    pred = mu + alpha.values[:, None] + beta.values[None, :]
    resid = M.values - pred
    ss_tot = ((M.values - mu) ** 2).sum(); r2 = 1 - (resid ** 2).sum() / ss_tot

    # B: exchange rate vs anchor
    base_col = "D0_baseline"
    deltas = M[base_col].values[:, None] - M.values                    # positive = improvement
    anchor_i = rows.index("anchor")
    rhos = {}
    for i, r in enumerate(rows):
        if r == "anchor": continue
        mask = [j for j, c in enumerate(cols) if c != base_col]
        rhos[r] = pearsonr(deltas[anchor_i, mask], deltas[i, mask])[0]

    # C: ensemble dividend on the best row
    best_row = M.drop(index="anchor").mean(1).idxmin()
    oof_dir = Path(f"out/{task}_oof")
    tr = pd.read_csv(Path(spec["data_dir"]) / "train.csv").rename(columns=str.lower)
    y = tr["author"].astype("category").cat.codes.values
    def blend(paths):
        ps = [np.load(p) for p in paths]; n = min(p.shape[0] for p in ps)
        return log_loss(y[:n], np.mean([p[:n] for p in ps], 0))
    seeds = spec["seeds"]
    across_seeds = blend([oof_dir / f"{best_row}__{base_col}__{s}.npy" for s in seeds])
    dcols = [c for c in cols if c != base_col][: len(seeds)]
    across_data = blend([oof_dir / f"{best_row}__{c}__{seeds[0]}.npy" for c in dcols])
    single = M.loc[best_row, base_col]

    # D: replay curves
    rp = Path(f"out/{task}_replay.csv")
    fig, ax = plt.subplots(2, 2, figsize=(13, 10)); fig.suptitle(f"{task}: score-matrix pilot", fontsize=14)
    im = ax[0, 0].imshow(resid, cmap="RdBu_r", vmin=-abs(resid).max(), vmax=abs(resid).max())
    ax[0, 0].set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=7)
    ax[0, 0].set_yticks(range(len(rows)), rows, fontsize=8)
    ax[0, 0].set_title(f"A. interaction residuals | additive R\u00b2 = {r2:.3f}")
    plt.colorbar(im, ax=ax[0, 0], shrink=0.8)
    for r, rho in rhos.items():
        mask = [j for j, c in enumerate(cols) if c != base_col]
        ax[0, 1].scatter(deltas[anchor_i, mask], deltas[rows.index(r), mask], label=f"{r} (\u03c1={rho:.2f})")
    ax[0, 1].axline((0, 0), slope=1, ls="--", c="gray"); ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_xlabel("anchor \u0394logloss"); ax[0, 1].set_ylabel("row \u0394logloss")
    ax[0, 1].set_title("B. data-value transfer through the anchor")
    ax[1, 0].bar(["single cell", "blend across seeds", "blend across data states"],
                 [single, across_seeds, across_data], color=["gray", "steelblue", "darkorange"])
    ax[1, 0].set_ylabel("logloss (lower better)"); ax[1, 0].set_title(f"C. ensemble dividend ({best_row})")
    if rp.exists():
        rep = pd.read_csv(rp)
        for pol, g in rep.groupby("policy"):
            m = g.groupby("step").agg(c=("cum_cost_s", "mean"), b=("best_logloss", "mean"))
            ax[1, 1].plot(m.c, m.b, label=pol)
        ax[1, 1].legend(); ax[1, 1].set_xlabel("cumulative cost (s)"); ax[1, 1].set_ylabel("best logloss found")
        ax[1, 1].set_title("D. search policies, replayed on the measured matrix")
    fig.tight_layout(); fig.savefig(f"out/{task}_figure.png", dpi=160)

    print("\n===== SUMMARY (paste into the results email) =====")
    print(f"additive R^2: {r2:.3f}   (variance of E(a,D) explained by f(a)+g(D))")
    print(f"largest interaction residual: {abs(resid).max():.4f} logloss at "
          f"{rows[np.unravel_index(abs(resid).argmax(), resid.shape)[0]]} x "
          f"{cols[np.unravel_index(abs(resid).argmax(), resid.shape)[1]]}")
    for r, rho in rhos.items(): print(f"exchange rate rho[{r} <- anchor]: {rho:.2f}")
    print(f"ensemble: single {single:.4f} | across-seeds {across_seeds:.4f} | across-data {across_data:.4f}")
    print(f"figure: out/{task}_figure.png")

if __name__ == "__main__":
    main()
