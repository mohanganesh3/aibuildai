# Preregistration: AIBuildAI-DataMaster score-matrix mechanism screen

Created before any real-data cell was trained. Status: **protocol frozen; implementation and package
hashes pending**. Amendments require a dated entry before rerunning an affected cell.

## Questions

1. Does a two-way additive model trained on the `A + D - 1` cross predict unrevealed cells better
   than global-mean, row-only and column-only baselines?
2. Do anchor deltas predict non-anchor data-state deltas with useful error and cost savings?
3. Does a Sarvam-prior PUCT-style acquisition reduce cost-normalized regret relative to random,
   prior-free UCB1, additive greedy and prior greedy?
4. Does a predeclared three-data-state ensemble improve over a three-seed ensemble after reporting
   member quality and measured compute?
5. Is the insults in-place data-effect spread practically equivalent to zero under a 0.005 log-loss
   margin, or is it nonzero/inconclusive?

## Frozen design

- Spooky: 5 rows, 7 columns, 3 model seeds, 5 fixed folds, multiclass log loss.
- Primary canonical matrix: D0-D3. D4-D6 are noncanonical sensitivity only after manual approval.
- Fixed fold seed: 42. Fixed data-state seed: 20260710. Model seeds: 0,1,2.
- Frozen class order: alphabetical labels from the canonical source, persisted once and hash-checked.
- Primary ensemble row/members: `tfidf_lr`; seed ensemble D0 seeds 0/1/2; data ensemble seed 0
  at D0/D1/D3; probability averaging.
- Primary replay initialization: all row-D0 cells plus all anchor-column cells.
- Primary cost: process CPU seconds plus first-touch column preparation; wall time is secondary.
- Bootstrap: 2,000 stratified paired resamples, RNG seed 20260710.
- Epsilon-optimal replay target: within 0.002 multiclass log loss of the best measured mean cell.
- Insults equivalence margin: 0.005 absolute binary log loss; official ROC AUC is co-primary context.
- Sarvam: `sarvam-105b`; 30 intended calls; 35 total HTTP attempts maximum; no outcomes in prompts.

## Interpretive constraints

- Full-matrix R-squared is descriptive; held-out completion is the additivity test.
- Anchor correlations have few correlated transformations and are exploratory.
- Offline acquisition demonstrates ordering on one measured matrix, not a deployed online scheduler.
- Equal member count is not equal compute; costs are reported explicitly.
- Gutenberg results are never labeled canonical benchmark performance.
- One small text task cannot establish high-tier, vision, healthcare or production integration claims.

## Freeze fields completed immediately before real-data smoke

- Pilot Git commit: `PENDING`.
- Grid spec SHA-256: `PENDING`.
- Source train/test SHA-256: `PENDING`.
- Fold manifest SHA-256: `PENDING`.
- Python/package lock SHA-256: `PENDING`.
- Sarvam prompt-template SHA-256: `PENDING`.

## Amendments

None.
