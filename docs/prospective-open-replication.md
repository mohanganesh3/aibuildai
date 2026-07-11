# Prospective open-data replication protocol

Status: **frozen after completion of the preregistered Spooky pilot, but before downloading this
dataset, fitting any replication cell, or seeing any replication outcome**.

Decision date: 2026-07-11

## Why this extension exists

The preregistered Detecting Insults control is unavailable and remains
`not_estimable_source_unavailable`. It is not replaced, and no Spooky hypothesis or conclusion may
be revised using this extension. This is a separately named prospective replication intended to test
whether the observed score-lattice structure is task-specific.

## Dataset selection rule and frozen source

The extension uses the first dataset satisfying all of these pre-outcome criteria: official public
repository; direct download with no account or competition acceptance; explicit permissive license;
English short-text binary classification; at most 10,000 rows; no missing text/labels; and compatible
with the immutable text judge without changing model templates. The UCI **SMS Spam Collection** is
the selected dataset: 5,574 labeled messages, DOI `10.24432/C5CC84`, UCI dataset id 228, and CC BY
4.0. The official page is `https://archive.ics.uci.edu/dataset/228/sms`; the direct archive is
`https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip`.

Acquisition must retain the raw archive, strict UTF-8 parsing, all official rows, source and CSV
SHA-256 values, class counts, and a normalized-duplicate audit. Conflicting duplicate labels fail
closed. The test CSV is header-only because the scientific endpoint is aligned five-fold OOF on all
official rows.

## Frozen replication design

- Rows: hash-logistic anchor, word/character TF-IDF logistic regression, ComplementNB.
- Data states: D0 unchanged, D1 normalize/deduplicate, D2 5–1,000-character filter, D3 training-fold
  minority oversampling.
- Three model seeds, data seed 20260711, five `StratifiedGroupKFold` folds grouped by normalized-text
  hash, and immutable ID/class/fold ordering.
- Co-reported metrics: binary OOF log loss and ROC AUC. Primary structural comparisons use log loss.
- 2,000 paired class-stratified bootstrap resamples. The 0.005 log-loss equivalence margin is retained
  for descriptive comparability, not used to re-estimate the unavailable H5.
- CPU-first execution; no GPU dependency; no paid Sarvam calls. Replication policy evidence is
  structural and prior-free.

## Questions and interpretation rules

1. Does an additive row-plus-column model again predict missing cells with low held-out completion
   error and zero/low selection regret?
2. Do data-state deltas measured on the cheap anchor transfer in direction to the two stronger rows?
3. Does any in-place data state materially change the fixed TF-IDF row under paired uncertainty?

All outcomes are reported, including null or adverse ones. This is an exploratory replication frozen
prospectively with respect to its own outcomes, not a direct AIBuildAI or DataMaster paper
reproduction. It cannot establish production superiority or erase the one-task limitation of the
primary preregistration; it can only provide independent mechanism evidence on a second public task.

