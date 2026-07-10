# Research claim ledger

Status: verified from primary papers and pinned official repositories on 2026-07-10. Historical
assistant prose is not evidence. Every professor-facing claim must be traceable to this ledger or to
an immutable measured artifact produced by the pilot.

## Pinned sources

- AI-Build-AI commit `7ec8b1df8523989b4bed682d34aa863e4c289ee5`, MIT.
- DataMaster commit `bdecba346277bdad43c63e5003d4f9fe13689803`, Apache-2.0.
- EvoMaster commit `36a52bc6c42a6b9fd710a41c52f3c3bb948b9ac9`, Apache-2.0.
- AIBuildAI v1: arXiv `2604.14455v1`.
- AIBuildAI-2: arXiv `2605.27873v1`.
- DataMaster: arXiv `2605.10906v2`.
- ML-Master 2.0: arXiv `2601.10402`.
- AIRA-dojo: arXiv `2507.02554`.
- Closest explicit direction-selection prior art: RD-Agent(Q), arXiv `2505.15155`.

## Verified claims safe to quote with attribution

1. AIBuildAI v1 reports 63.1% overall MLE-Bench medal rate and 77.27%, 61.40%, and
   46.67% on low, medium, and high splits.
2. The AIBuildAI-2 preprint reports 70.7% overall and 81.82%, 73.68%, and 46.67% on the
   same splits. This is an author-reported result, not a current official leaderboard entry.
3. Both systems use a hierarchical manager and seven parallel candidate repositories. AIBuildAI-2
   adds an evolving hierarchical knowledge system; current product documentation advertises
   cross-run memory and replay.
   The current public V2.5 product is a compiled, subscription-gated Linux binary and documents
   Anthropic or DeepSeek as model providers; it does not document a Sarvam/custom-base-URL seam.
4. Public AIBuildAI artifacts contain substantial feature engineering and a prose
   `data_pipeline` field. That field is evidence of data-related planning but has no public schema or
   executable actuator contract.
5. DataMaster reports 35.91% to 68.18% medal rate and 22.73% to 45.45% gold rate in its
   Algo-only MLE-Bench Lite setting, under its reported 12-hour GLM-5 evaluation.
6. The same DataMaster paper reports Full-code 45.45% to 72.73% and Algo-only 35.91% to
   68.18%. This supports robustness to scaffold completeness, not cross-architecture additivity.
7. DataMaster reports about 2,690K input tokens, 596K output tokens, USD 1.61, and 718.7
   minutes per task. Its node table reports Black nodes at roughly 3x Red API cost and 2.4x total time.
8. On a ten-task ablation subset, DataMaster reports full-memory best-gold 80% versus 20% without
   memory. The subset size and evaluation context must accompany the number.
9. DataMaster's public assembly contract is BaseDataLoader + MyDataLoader + training template.
   Its CLI accepts `--initial-code`, but the initial agent is asked to refactor that code.
10. ML-Master 2.0 reports 56.44% overall MLE-Bench performance. In DataMaster's matched table it
    records 40.91% medal and 27.27% gold versus DataMaster's 68.18% and 45.45%.
11. AIRA-dojo documents a material validation-versus-held-out selection gap. This directly motivates
    immutable validation identities and non-oracle policy replay.

## Corrections that must accompany the design

- Replace “AIBuildAI searches only algorithms” with: it can edit preprocessing, but lacks a
  first-class, persistent and auditable external-data/data-state search arm.
- Replace “high tier is saturated” with: its reported aggregate did not move; this motivates but does
  not prove a model-side ceiling.
- Replace “DataMaster cannot modify the algorithm” with: its dedicated editor targets loaders, while
  unrestricted Bash means immutability needs independent enforcement.
- Replace “`--initial-code` directly plugs in a frozen candidate” with: it is an LLM-mediated adapter
  input; deterministic template seeding is future integration work.
- Replace “ML-Master proves fusion fails” with: it is a relevant generalist baseline, not a controlled
  causal ablation.
- Replace “no one jointly optimizes data and models” with a differentiated claim acknowledging
  RD-Agent(Q), Curation-Bench, DataAgent, Pioneer Agent, and PostTrainBench.
- Replace “PUCT” with “PUCT-style acquisition” unless a real revisitable tree, priors, Q values, visit
  counts, and dynamic selection are implemented.

## Hypotheses this pilot tests rather than assumes

- Two-way additive structure predicts held-out algorithm-data cells.
- Anchor data effects predict effects on more expensive algorithm rows.
- A common `A + D - 1` cross plus targeted interaction acquisitions reduces regret relative to
  uninformed acquisition.
- Sarvam priors are calibrated and improve acquisition under measured cost.
- A predeclared data-state ensemble offers a diversity dividend over a seed ensemble after accounting
  for individual quality and compute.
- The insults stress test is practically equivalent to zero under a predeclared margin.

## Scope-safe conclusion template

This is a mechanism-screening pilot on small text tasks. It can support or reject specific structural
hypotheses and demonstrate a reproducible external adapter prototype. It cannot establish production
AIBuildAI integration, high-tier rescue, healthcare transfer, checkpoint inheritance, or general
benchmark superiority.
