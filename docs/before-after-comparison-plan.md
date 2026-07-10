# Frozen before/after comparison plan

Status: approved before any measured cell or real Sarvam request.

Scope clarification (2026-07-10, before any measured outcome): this document freezes the initial
fixed-row mechanism screen and product-artifact comparison. It is an ablation inside, not the final
definition of, the proposed “after” system. The authoritative final target and matched `A`, `D`,
`SEQ`, `ALT`, `U`, and exhaustive comparison are in
[`final-unified-system-plan.md`](final-unified-system-plan.md).

## Research object

The integration treats AIBuildAI candidate artifacts as algorithm states and DataMaster-style
executable loader artifacts as data states. A unified manager schedules typed model/data edges over
their Cartesian score lattice. Sarvam supplies configuration-only gain/cost priors; measured rewards,
anchor transfer, and additive completion correct those priors.

This is deliberately stronger than attaching a fourth independent agent: both levers share an
immutable validation universe, memory, data pool, artifact hashes, resource accounting, and a single
acquisition policy.

## Comparison tiers

1. **Product evidence:** pinned AIBuildAI papers/current artifacts plus one bounded AIBuildAI V1.0.2
   run through the mock-verified Sarvam gateway. V2.5.5 remains documentation/static-seam evidence
   because no active Max login is available; V1 is never mislabeled as V2.5.
2. **Runnable baseline:** frozen algorithm rows evaluated on D0 under the same folds and accounting.
3. **Data-agent matrix:** the same rows across executable in-place data states, with external states
   only in a separately approved sensitivity analysis.
4. **Unified scheduler:** identical measured matrix replayed under random, prior-free UCB1, additive
   greedy, Sarvam-prior greedy, and PUCT-style hierarchical acquisition.
5. **Agent adapter demonstration:** DataMaster receives a candidate artifact, proposes data changes,
   and the immutable judge accepts only loader/data-state outputs while rejecting algorithm hash drift.

Product, baseline, and prototype results are never conflated. The public AIBuildAI V2.5 documentation
names Anthropic/DeepSeek, not Sarvam or a custom base URL; an undocumented bypass will not be invented.

## Exact product before/after

- **Before:** freeze the accepted `aibuildai_candidate.py` SHA-256 from the bounded V1.0.2 run, then
  evaluate that exact algorithm plugin on D0 with the immutable OOF folds.
- **After (predeclared):** evaluate the same algorithm SHA on D1 and D3 and on the one Sarvam
  data-agent edge frozen before outcomes. Report every component and the predeclared D0/D1/D3
  probability ensemble; do not select the best displayed column and call it the integration result.
- **Integrity:** `src/integration_contract.py` rejects algorithm-side I/O and loader-side model code,
  runs each loader twice, and records both hashes in every cell. The pinned DataMaster AST audit is in
  `docs/evidence/datamaster_reference_contract.json`.
- **Generation budget:** AIBuildAI profile `aibuildai-v1-spooky-candidate-v1` permits at most 35
  upstream attempts, 4,096 completion tokens per attempt, and INR 21 reserved worst case. The agent
  itself is limited to one candidate, three sub-agent calls, zero API retries, eight minutes per
  sub-agent, and twenty minutes for the pipeline.
- **Primary failure rule:** if that profile emits no accepted candidate, report AIBuildAI-only as a
  failed/censored product action. A separately named filesystem-confined rescue may create a bridge
  artifact for downstream integration, but it does not replace or improve the primary product label.
- **Observed fallback rule:** both bounded product attempts emitted no candidate. The bridge is now a
  contract-pinned copy of the preregistered `tfidf_lr` row with manifest role
  `controlled_bridge_algorithm`. Its D0/D1/D3/DataMaster results are a controlled data ablation, not
  an AIBuildAI before/after score. Product A is reported separately with candidate count zero.
- **Data-edge budget:** profile `datamaster-spooky-loader-v1` permits exactly one upstream attempt,
  500 completion tokens, and INR 1 reserved worst case. Invalid output is not retried under the same
  profile.

At current official prices, full-context/output reservation bounds are about INR 20.64 for the product
profile and INR 0.52 for the data-edge profile. These are safety bounds, not expected spend. The
separate 35-attempt prior protocol remains below about INR 18.52 even under the deliberately
impossible assumption that every prompt fills the entire 128K context. Aggregate worst case is under
INR 40, far below the INR 953 account ceiling.

## Matched axes

- task/source hashes and validation folds;
- model/data seeds and scoring identities;
- process CPU, wall time, peak process RSS, API tokens, and INR estimate;
- available information at each acquisition decision;
- stopping budget and failure/censoring rules;
- OOF prediction alignment and ensemble member count.

## Primary outcomes

- multiclass/binary OOF log loss and control-task ROC AUC;
- completion RMSE/regret beyond the `A + D - 1` cross;
- anchor transfer error and CPU ratio;
- data-state versus seed ensemble delta with paired interval;
- regret-cost/AURC and epsilon-optimal acquisition outcomes;
- Sarvam gain/cost calibration, sign/rank accuracy, tokens, and INR cost;
- DataMaster proposal acceptance, algorithm-hash violations, and reusable data-state yield.

## Claim boundary

A successful pilot demonstrates a reproducible external integration mechanism and evidence for or
against its structural hypotheses. It does not establish production private-engine integration,
high-tier benchmark superiority, healthcare transfer, or checkpoint inheritance.
