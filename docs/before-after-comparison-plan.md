# Frozen before/after comparison plan

Status: approved before any measured cell or real Sarvam request.

## Research object

The integration treats AIBuildAI candidate artifacts as algorithm states and DataMaster-style
executable loader artifacts as data states. A unified manager schedules typed model/data edges over
their Cartesian score lattice. Sarvam supplies configuration-only gain/cost priors; measured rewards,
anchor transfer, and additive completion correct those priors.

This is deliberately stronger than attaching a fourth independent agent: both levers share an
immutable validation universe, memory, data pool, artifact hashes, resource accounting, and a single
acquisition policy.

## Comparison tiers

1. **Product evidence:** pinned AIBuildAI papers, current public artifacts, and a current product run
   only if a legitimate installed plan/provider seam is available.
2. **Runnable baseline:** frozen algorithm rows evaluated on D0 under the same folds and accounting.
3. **Data-agent matrix:** the same rows across executable in-place data states, with external states
   only in a separately approved sensitivity analysis.
4. **Unified scheduler:** identical measured matrix replayed under random, prior-free UCB1, additive
   greedy, Sarvam-prior greedy, and PUCT-style hierarchical acquisition.
5. **Agent adapter demonstration:** DataMaster receives a candidate artifact, proposes data changes,
   and the immutable judge accepts only loader/data-state outputs while rejecting algorithm hash drift.

Product, baseline, and prototype results are never conflated. The public AIBuildAI V2.5 documentation
names Anthropic/DeepSeek, not Sarvam or a custom base URL; an undocumented bypass will not be invented.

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
