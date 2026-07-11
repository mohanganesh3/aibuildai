# Prospective grouped-domain external-data validation

Status: **frozen before retrieving the target archive, reading any target row, fitting any target
cell, or observing any target outcome**. Only the official UCI dataset card and its aggregate counts
were inspected when this protocol was written.

Date frozen: 2026-07-11 (Asia/Kolkata).

## Why this experiment exists

The completed Spooky and SMS experiments are useful engineering and negative scientific evidence,
but they cannot establish the proposed contribution. The actual AIBuildAI product run emitted no
candidate, the admitted DataMaster in-place loader did not improve Spooky, and the first unified
policy exhausted its legal lattice. A defensible follow-up must therefore test the two missing
claims directly:

1. a released-DataMaster-compatible red path can search more than one public catalog, select a
   licensed external dataset without target outcomes, and expose it as a hash-pinned data state;
2. a structural joint scheduler can stop before exhaustive evaluation on a genuinely unseen task
   while retaining the best useful algorithm/data combination.

This is a small prospective validation of those mechanisms. It is not a reproduction of either
parent paper and cannot establish state-of-the-art performance.

## Target task and immutable evaluation universe

- Target: UCI **YouTube Spam Collection**, dataset 380, DOI `10.24432/C58885`, CC BY 4.0.
- Official card: `https://archive.ics.uci.edu/dataset/380/youtube%2Bspam%2Bcollection`.
- Frozen download URL:
  `https://archive.ics.uci.edu/static/public/380/youtube%2Bspam%2Bcollection.zip`.
- Public metadata available before the freeze: 1,956 comments from exactly five videos; 1,005 spam
  and 951 ham in aggregate; no missing values.
- Each video is one immutable group. Five-fold evaluation is leave-one-video-out: no comment from a
  held-out video may enter its fold's model fit or data transform.
- Primary metric: pooled out-of-fold binary log loss. Secondary metrics: ROC AUC, per-video log
  loss, and worst-video log loss.
- Before folds, exact whitespace/casefold-normalized target duplicates are reduced to their first
  occurrence in official file/chronological order after proving their labels do not conflict. This
  prevents repeated comments from leaking between held-out videos; both raw and canonical counts
  are reported.
- The archive bytes, canonical CSV bytes, row IDs, group assignment, and fold manifest are all
  SHA-256 pinned on first acquisition. A mismatch aborts rather than regenerates silently.

The target archive is deliberately absent at freeze time. The acquisition program validates the
five expected source files, official per-video row/class counts, schema, label mapping, unique row
identity, and normalized duplicate conflicts before producing any runner input.

## External discovery and Data Pool contract

Before target retrieval, one bounded red-node decision searches two live public catalogs with the
query `spam`: UCI's dataset catalog and Hugging Face's public dataset API. The implementation loads
the pinned released DataMaster UCT class and released red system prompt. Deterministic gates reject
private/gated data, missing or incompatible licenses, non-English corpora, non-text features,
incompatible labels, target-dataset mirrors, and sources without inspectable provenance/schema.

The red node receives catalog metadata and hashes only: no target row, label, fold, score, or model
outcome. It may select one eligible source or abstain. It is called once through the budget gateway,
with structured output and no retry. The complete raw catalog responses, normalized decisions,
released-code hashes, request hash, usage, and selection are written to a content-addressed manifest.

The already acquired official UCI SMS Spam Collection is an eligible shared-Data-Pool artifact only
if all of these frozen checks pass:

- UCI dataset 228, DOI `10.24432/C5CC84`, CC BY 4.0;
- raw archive, normalized train CSV, and acquisition-manifest hashes match their pinned values;
- labels map exactly from `ham/spam` to the target's `ham/spam` order;
- exact normalized duplicates and contiguous 8-token overlaps with any target text are removed from
  the auxiliary pool before fold construction;
- the auxiliary row appears only in transformed training state manifests and never in target OOF
  identity or validation ancestry.

Selection does not imply usefulness. A legal source that harms the target is a measured negative
result.

## Frozen matrix

Four algorithm states and six data states give 24 logical cells. Every logical cell is evaluated
over model seeds `[0, 1, 2]`; seeds are repeated fits, not independent datasets.

Algorithm rows, in order:

1. `anchor`: fixed hash-vectorizer logistic regression;
2. `aibuildai_controlled`: the pre-existing hash-pinned controlled algorithm plugin (word+character
   TF-IDF logistic regression); this exercises the AIBuildAI algorithm boundary but is **not** an
   artifact emitted by the failed AIBuildAI product run;
3. `cnb`: fixed ComplementNB text model;
4. `lgbm_svd`: fixed TF-IDF/SVD/LightGBM model.

Data columns, in order:

1. `D0_baseline`: original fold-training rows;
2. `D1_clean`: training-only normalization and same-label exact deduplication;
3. `D2_lenfilter`: fixed 5--1,000 character training-only filter;
4. `D3_rebalance`: fixed minority oversampling;
5. `D4_external_025`: selected external source appended per class at 0.25 times the target
   fold-training class count;
6. `D5_external_075`: the same operation at 0.75 times the target fold-training class count.

The external dose is capped by unique eligible source rows and sampled without replacement using a
hash-derived data seed. The source selection, label map, dose, folds, rows, and hyperparameters are
frozen before target retrieval.

## Live unified scheduler v2

The scheduler observes only completed logical-cell mean log loss and measured process cost. It never
receives the hidden matrix.

1. Evaluate the structural cross `A + D - 1`: `(anchor,D0)`, every other algorithm at `D0`, and
   every other data state at `anchor` (9 cells).
2. Fit the additive completion
   `L(a,d) = L(a,D0) + L(anchor,d) - L(anchor,D0)`.
3. Rank unobserved cells by predicted loss, with deterministic row/column tie-breaking. External
   columns carry the frozen higher interaction-risk flag because neither earlier task contained a
   successful external red edge.
4. Evaluate at least two and at most four interaction probes. After each probe, record its additive
   residual and recompute the best remaining lower bound.
5. Stop early only after at least two probes when every observed interaction residual is at most
   `0.008` log loss in magnitude and no remaining cell can beat the best observation by more than
   `0.002` under that frozen residual bound. Otherwise stop after four probes.

Thus the live policy evaluates 11--13 of 24 cells. Its decision ledger is append-only and
content-addressed. Only after its terminal decision may the remaining cells be evaluated for the
exhaustive oracle comparison.

The `0.008` interaction tolerance is fixed above the larger prior-task cross-validation RMSE
(SMS: approximately 0.00741; Spooky: approximately 0.00419). It is not tuned on YouTube.

## Matched systems and primary decisions

All systems use the same frozen cell artifacts, seed aggregation, OOF universe, and measured process
cost accounting.

- `C0`: anchor/baseline only.
- `A`: all four algorithm rows on `D0` only. This is a bounded model-arm surrogate, not actual
  AIBuildAI product performance.
- `D`: anchor across all six data states.
- `SEQ`: run `A`, select its best `D0` row, then evaluate that row on every remaining data state.
- `ADD`: the 9-cell structural cross, select the additive predicted minimum.
- `U2`: the prospective live scheduler above.
- `RANDOM`: 10,000 frozen-seed random cell orders at the exact U2 logical-cell count and measured
  cost envelope.
- `X`: all 24 cells; an evaluation oracle, never a deployable policy.

Primary scheduler success requires both:

1. `selection_regret(U2, X) <= 0.002` pooled OOF log loss;
2. U2 evaluates at most 13/24 logical cells.

Primary external-data effect is the prospectively fixed comparison
`aibuildai_controlled x D5_external_075` versus
`aibuildai_controlled x D0_baseline`. Report its paired log-loss delta, hierarchical
video/comment bootstrap 95% interval, ROC-AUC delta, per-video deltas, and worst-video delta. A
directional improvement requires delta `<= -0.002`; otherwise it fails or is inconclusive. D4 is a
predeclared dose-response diagnostic, not a replacement endpoint.

Randomization uncertainty is paired at the OOF-row level and blocked by video. Model seeds are
ensembled before inferential comparisons. With only five domains, intervals are descriptive and no
universal generalization claim is permitted.

## Failure and claim rules

- Every frozen cell and every system is reported regardless of direction.
- No post-outcome replacement task, row, column, metric, threshold, source, dose, or scheduler rule.
- Missing/invalid source selection means the red node abstained; it is not silently replaced.
- Any target/source overlap that survives the contamination gate aborts the external states.
- A U2 miss, harmful external data, failed AIBuildAI product action, or non-transferable additive
  structure remains in the professor report as a result.
- Passing this one task supports only a research-prototype claim. It does not establish paper-level
  generality, superiority over the parent papers, or readiness for a production merge.

## Frozen red-node outcome (recorded before target retrieval)

The single permitted call completed on 2026-07-11 and selected `uci:228`. The decision used the
released UCT red node and red system prompt, searched both frozen UCI and Hugging Face catalog
responses, and admitted the already pinned official UCI SMS Data Pool artifact. It did not retrieve
or inspect the YouTube archive.

- Provider profile: `datamaster-youtube-open-red-v1`; attempts: 1/1; no retry.
- Usage: 3,682 prompt, 134 completion, 3,816 total tokens; charged INR `0.016872000`.
- Catalog artifact SHA-256:
  `848e823741963246b36ba8d30900c857882b202bd83b14d68cf37a2c42727212`.
- Selection manifest SHA-256:
  `18607abb066249daeaf311c27ada54d1abea424d9556a52f03393005f398b770`.
- Selected source: UCI SMS Spam Collection, DOI `10.24432/C5CC84`, CC BY 4.0;
  source-train SHA-256
  `5c8bed79df090faaa2332484b2e4a462629cc8c4faa3c24cbd9caa72fd6b3b88`.

The executable spec pins the selection-manifest hash above. It is frozen in Git before the target
acquisition command is allowed to run.

## Acquisition amendment 1 (before any model cell)

The first strict parse on 2026-07-11 aborted before writing runner data because the official source
does not satisfy the provisional assumption that `COMMENT_ID` is unique. A read-only structural
audit of archive SHA-256
`bd6182891adb3cfc8334b82c062176dfbebc563bf0ba07e31c2645f916865a0a` found two repeated-ID
groups/two extra rows in the Eminem file and one repeated-ID group/one extra row in the Shakira
file. Every repeated ID had identical text and label; no disagreement group was found.

The acquisition validator is therefore amended to audit, not require, source `COMMENT_ID`
uniqueness. Canonical identity remains the already specified composite of video, official source
position, and a `COMMENT_ID` hash, so it stays unique. The predeclared normalized-text deduplication
will remove the identical repeated records before folds. No model was fitted, no OOF artifact or
result file existed, and no task, treatment, metric, threshold, or scheduler rule changed when this
amendment was made.
