# Score-matrix pilot: scientific execution protocol

Status: authoritative protocol before measured results. Conflicts in inherited scripts or historical
prompts are resolved in favor of this document and the six original hard invariants.

## 1. Immutable evaluation universe

Read the original training CSV once. Create a canonical manifest in file order with:

`position, original_id, label, text_sha256, fold_id`.

- IDs must be non-null and unique; texts non-null; labels exactly the frozen class order.
- Compute deterministic five-fold stratification with seed 42 only on these rows. Normalized exact
  duplicate texts are a single grouping unit and must be assigned to the same fold; conflicting-label
  duplicate groups are a hard failure.
- Serialize source hash, ID, label and fold deterministically, then SHA-256 the bytes.
- Create the manifest/hash under an exclusive lock. Every process recomputes and compares it.
- Any mismatch is a hard failure; no code path may bypass it for filtered or external columns.
- Audit normalized exact duplicates spanning folds before accepting the real-data smoke.
- Every original ID must be validation exactly once and training exactly four times.

Every OOF artifact must contain `N_original x K` probabilities in canonical ID/class order, plus a
sidecar containing IDs, folds, source/spec/fold/data-state hashes, seed and class order. Reject NaN,
Inf, out-of-range probabilities, rows not summing to one, unfilled rows, or any ID mismatch.

## 2. Fold-local data-state construction

Select train and validation original IDs first. Only the training partition may enter a row-changing
operation. A fixed `data_seed`, separate from model seeds, materializes the same data state for every
algorithm and model seed.

- D0: unchanged training rows.
- D1: normalize and deduplicate training rows; validation membership and raw identity stay fixed.
- D2: length-filter training rows only.
- D3: pair only training IDs, store both parents, mark generated rows synthetic/train-only.
- D4-D6: append only approved, decontaminated external rows marked external/train-only.
- D6 additionally normalizes/deduplicates the training state.

For a given column/fold, store and assert the same data-state hash across all rows and model seeds.
Build a fresh model and preprocessing pipeline per fold. MLP TF-IDF and SVD fit only on that fold's
final training state; call `eval()` before inference and set deterministic fold seeds.

## 3. External-data sensitivity arm

D0-D3 are the primary in-place matrix. D4-D6 are noncanonical sensitivity analyses and cannot be
reported as canonical MLE-Bench results.

Before any external network request, require a manual approval artifact containing competition URL,
approval date, approver and interpretation. A Boolean YAML flag alone is insufficient.

For Gutendex:

- Record query, book ID, exact author metadata, language, copyright flag, URL, retrieval time, and
  raw-content SHA-256.
- Reject ambiguous authorship, non-English works and copyright-flagged records.
- Strip Gutenberg headers/footers and retain sentence/book provenance.
- Exclude an entire book if any normalized contiguous eight-word span overlaps any original train or
  test row. Then re-run sentence-level exact and eight-word checks.
- Bind cache validity to train hash, test hash, external config hash and tokenizer version.
- On cache load, rerun the contamination assertions and save rejection counts.
- The test file is used only for one-way exclusion, never fitting, scoring or tuning.

Even with these controls, same-author external text remains a limitation and is reported separately.

## 4. Atomic execution and resource accounting

- Use a per-cell OS file lock for claims; locks release automatically after crashes.
- Write OOF, metadata and full-precision result JSON to temporary files, validate, then `os.replace`.
- Build `results.csv` deterministically from completed per-cell JSON under a merge lock.
- A cell is complete only if its result and validated OOF artifacts agree.
- Pre-materialize and lock shared external caches before launching workers.

Record wall time, process user/system CPU, peak RSS, preparation time and model time separately.
Run workers on disjoint CPU affinity groups with fixed native thread limits. Concurrent wall time is a
secondary sensitivity measure; replay's primary cost is process CPU seconds plus one-time column
preparation cost. Sarvam tokens/rupees are a separate resource axis.

## 5. Additivity and anchor transfer

For each aligned OOF cell, compute full-precision per-example log loss and aggregate loss. Report:

- descriptive full-matrix additive R-squared;
- row-only versus row+column partial R-squared;
- interaction RMSE, maximum residual and interaction variance fraction;
- seed-wise values and stratified paired-bootstrap 95% intervals;
- leave-one-cell-out additive prediction error;
- primary completion test: reveal all row baselines plus all anchor-column cells (`A + D - 1`), fit
  additive effects, and report RMSE/regret on the unrevealed interaction cells.

For each non-anchor row and nonbaseline column use seed-paired effects
`delta = loss(row,D0,seed) - loss(row,D,seed)`. Report Pearson, Spearman, slope/intercept, sign
agreement, MAE and bootstrap intervals. Add leave-one-column-out prediction versus a zero-effect
baseline and the measured anchor/full-row CPU ratio. Six nonbaseline columns are low-powered and
correlated; correlations are exploratory.

## 6. Ensemble comparison

Primary row is preregistered as `tfidf_lr`; selecting the empirical winner is secondary.

- Seed ensemble: D0 seeds 0,1,2.
- Primary data-state ensemble: seed 0 at predeclared D0,D1,D3.
- Same three members, same OOF IDs and fixed averaging rule.
- Report each component loss, mean component loss, ensemble loss, diversity dividend, process CPU
  cost and a Pareto/cost comparison.
- Probability averaging is primary. Rank blending, if reported, is a separately labeled analysis.
- Use paired bootstrap intervals for data-state minus seed-ensemble loss.

## 7. Offline acquisition replay

Every policy begins with the same measured cross: all rows at D0 plus every column on the anchor.
Charge that common cost. Policies then choose only among unrevealed interaction cells.

- Uniform random.
- Prior-free UCB1: row reward statistics; within-row action order independent of Sarvam.
- Additive-completion greedy baseline.
- Sarvam-prior greedy.
- Precisely documented PUCT-style hierarchical acquisition.

No policy may inspect an unobserved score. Gain is relative to that row's own D0. Freeze constants on
synthetic matrices before results. Outcomes: regret at fixed cost fractions, area under regret-cost,
and median/probability of reaching an epsilon-optimal set. Exact-best time is secondary. Censor
failures rather than inventing ratios. Include a noisy replay where one seed is observed and remaining
seeds define held-out utility.

## 8. Sarvam isolation

- Replace the exposed key before use; load only via process environment.
- Use official `/v1/chat/completions`, model `sarvam-105b`, and strict JSON schema.
- Hash/freeze the prompt template before results and send no measured output to Sarvam.
- D0 prior is deterministic zero; request 30 nonbaseline priors.
- Count every HTTP attempt globally; maximum 35 including retries.
- Cache sanitized raw content, parsed JSON, status, latency and usage—never headers or secrets.
- Stop if over 10% of intended priors fail after the global attempt budget.
- Verify UCB output is byte-identical when priors change.
- Report prior gain/cost calibration, sign accuracy, rank correlation, token use and actual INR cost.
- AIBuildAI/DataMaster calls are not charged against the 35-attempt prior ledger. Each product or
  adapter run instead requires a separately frozen profile (attempts, output tokens, INR), while all
  profiles remain below the INR 953 account ceiling in aggregate.
- Product calls use the localhost budget forwarder. It disables retries, reserves the official full
  context/output worst case before forwarding, counts every upstream attempt, and keeps the upper
  bound on any error or missing usage. Non-chat/token-count probes never reach Sarvam.

## 9. Insults stress test

DataMaster's reported zero is motivation, not a guaranteed control outcome. Preserve canonical IDs
and validation distribution; apply clean/filter/oversampling only to training folds. Record official
ROC AUC and binary log loss. Add a deterministic row-reordering placebo that must reproduce D0
within numerical tolerance. Predeclare an equivalence margin of 0.005 absolute log loss; call the
spread near-zero only when the bootstrap upper confidence bound lies below it. Otherwise report
nonzero or inconclusive. This does not reproduce DataMaster's external search setting.

## 10. Mandatory pre-smoke tests

1. Canonical schema, source hashes, IDs and class order.
2. Deterministic folds and deliberate hash-mismatch failure.
3. Identical validation identity/order for every column.
4. No validation ID reaches a training transform.
5. Synthetic/external ancestry is train-only.
6. Complete aligned OOF probabilities and metadata.
7. Validation sentinel absent from every fold-fitted vectorizer/SVD fit.
8. External gate refuses before network access.
9. External cache invalidation and overlap rejection.
10. Same data-state hashes across rows/seeds.
11. Double-claim race and kill/resume behavior.
12. Concurrent shards yield one artifact per cell.
13. Synthetic additive/interacting matrices recover known structure.
14. Ensemble rejects shuffled IDs/classes.
15. Replay has no oracle access; UCB ignores priors.
16. Mock API enforces attempt ceiling and redaction.
17. Real launcher enforces thread pools/affinity.
18. Synthetic tiny end-to-end smoke before Kaggle data.
19. AIBuildAI plugin AST/hash audit rejects file/network access and loads a fresh estimator.
20. DataMaster plugin rejects model operations, unknown ancestry, relabeling, excessive expansion,
    and nondeterminism; separated-node audit proves the algorithm template is byte-identical.
21. Anthropic product and direct OpenAI data-agent paths each traverse the same fail-closed rupee and
    attempt ledger under distinct frozen profiles.

Analysis refuses incomplete matrices, mismatched hashes or invalid artifacts. The professor-facing
claim remains “mechanism-screening pilot,” never “completed AIBuildAI-DataMaster integration.”
