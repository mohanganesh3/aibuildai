# Preregistration: AIBuildAI-DataMaster score-matrix mechanism screen

Created before any real-data cell was trained. Status: **protocol and implementation frozen; STOP 1
smoke passed and full primary workers authorized; external-data gate remains closed**. Amendments
require a dated entry before rerunning an affected cell.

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
- Fixed fold seed: 42. Normalized exact duplicate texts are grouped into one fold. Fixed data-state
  seed: 20260710. Model seeds: 0,1,2.
- Frozen class order: alphabetical labels from the canonical source, persisted once and hash-checked.
- Primary ensemble row/members: `tfidf_lr`; seed ensemble D0 seeds 0/1/2; data ensemble seed 0
  at D0/D1/D3; probability averaging.
- Primary replay initialization: all row-D0 cells plus all anchor-column cells.
- Primary cost: process CPU seconds plus first-touch column preparation; wall time is secondary.
- Bootstrap: 2,000 stratified paired resamples, RNG seed 20260710.
- Epsilon-optimal replay target: within 0.002 multiclass log loss of the best measured mean cell.
- Insults equivalence margin: 0.005 absolute binary log loss; official ROC AUC is co-primary context.
- Sarvam: `sarvam-105b`; 30 intended calls; 35 total HTTP attempts maximum; no outcomes in prompts.
- Prior profile `sarvam-spooky-priors-v1`: 35 attempts, 300 output tokens per attempt, INR 19
  worst-case reservation. The collector accepts only its matching localhost budget profile.
- Pilot-wide profile registry: exact named profiles reserve at most INR 99.8 across groups, INR 0.2
  stays unallocated, and a shared locked guard hard-stops total committed reservation above INR 100.
- Insults control: rows `anchor`, `tfidf_lr`, `cnb`; substantive columns D0 unchanged, D1
  normalize/deduplicate, D2 5–1,000-character filter, D3 full minority oversampling; P0 is a
  deterministic row-reorder placebo. Primary control row is the three-seed `tfidf_lr` probability
  ensemble. Equivalence requires the bootstrap upper 95% bound on D0–D3 log-loss spread below 0.005.
- Product artifact: AIBuildAI V1.0.2, one candidate, at most three sub-agent calls, zero API retries,
  eight minutes per sub-agent and twenty minutes total. Normalize only an accepted product artifact
  to the hash-pinned `build_model(seed, threads)` contract.
- Product budget profile `aibuildai-v1-spooky-candidate-v1`: 35 upstream attempts, 4,096 output
  tokens per attempt, INR 21 worst-case reservation.
- Separately labeled product-rescue profile `aibuildai-v1-spooky-candidate-rescue-v1`: eight upstream
  attempts, 4,096 output tokens per attempt, INR 4.8 worst-case reservation. It may create a bridge
  artifact after the primary product failure but may not revise the primary AIBuildAI outcome.
- Data-agent profile `datamaster-spooky-loader-v1`: one upstream attempt, 500 output tokens, INR 1
  worst-case reservation. Sarvam sees task/configuration and candidate hash but no measured outcome;
  it selects one trusted training-only catalog operation. Invalid output is not retried.
- Released-tree profile `datamaster-spooky-tree-v1`: outer safety ceiling 33 attempts, 3,000 output
  tokens, INR 19. The compatibility runner executes exactly the two released UCT-selected red/black
  nodes, one call each, at 1,200 requested tokens and zero retries. Red can only abstain while the
  external gate is closed; black uses the same trusted in-place catalog.
- Exact product comparison: before is the accepted AIBuildAI algorithm hash on D0; after keeps that
  hash fixed and reports D1, D3, the pre-outcome Sarvam/DataMaster-style edge, and the predeclared
  D0/D1/D3 probability ensemble. No empirical best-column relabeling is permitted. If AIBuildAI
  emits no accepted hash, the product comparison is reported as failed/censored and the same fixed-row
  analysis is separately relabeled a controlled-bridge data ablation.

## Interpretive constraints

- Full-matrix R-squared is descriptive; held-out completion is the additivity test.
- Anchor correlations have few correlated transformations and are exploratory.
- Offline acquisition demonstrates ordering on one measured matrix, not a deployed online scheduler.
- Equal member count is not equal compute; costs are reported explicitly.
- Gutenberg results are never labeled canonical benchmark performance.
- One small text task cannot establish high-tier, vision, healthcare or production integration claims.

## Freeze fields completed immediately before real-data smoke

- Pilot implementation commit (canonical server):
  `898bc76a970ab824b6a4fc27eb2c6aede9e02a6c`.
- Pilot implementation commit (local mirror):
  `432b169fb24e531043f8279f5782ab21024f57a9`.
- Primary grid file SHA-256:
  `5319407e103370a71be66956fd9d1085b32455db5726abeedced9bb3445a0497`.
- Primary scientific-spec SHA-256:
  `df50c27ef0cdbcd522e3e094757170ef30091dad37a16ba2a13412887254a6f4`.
- Canonical grid runner SHA-256:
  `fc16a1514b14939c0ff01c90f24fa0d89a17f9841fbae75a5c91bb2b4cae7a7f`.
- Source train SHA-256:
  `8bdfe94b21975a5d3b345367eb302223b156b4b1907f8d6ce1ac4137c9d9c23e`.
- Source test SHA-256:
  `46d670fa178a1701722b71f0c7140bdbcd36ddef4e1f36b52a2077cdedabe8b2`.
- Source manifest SHA-256:
  `52e14dd855e3320783c5f6e2c445b8954234ace108eb6a17a189f8a04bda03e6`.
- Fold manifest SHA-256:
  `42861b9a6a1e762469a25f7e0e30649ed0feab1992c87214b2ea981430544b9e`.
- Fold identity:
  `015f78f268f3c7abe44e6c4ec59316c9f7a77243b8ea24e5950536cddbea683d`.
- Duplicate audit SHA-256:
  `b20d5613a56f9caccd7b0bf419c4b47e4f79a2e6d58d1a00454ce552021d4124`.
- Python/package lock SHA-256:
  `15887044207a137d550c68ab782c30e8d98556b62d9d903c8de7250d3a21505b`.
- Sarvam prompt-template SHA-256:
  `8cbfc68c423f7b37be957ffe204a26612557d2e758dcd8332af56b5f6ab5e23e`.
- Sarvam data-agent prompt-template SHA-256:
  `c9cdc2e996f41cc3ecb586a05431846540c6f878fb41f61003c23157f6ba884c`.
- Real pre-outcome Sarvam prior cache SHA-256:
  `af76c72032f57499bea59cf954d91450894ea0332628b23c05be3550e49c0e25`.
- Real prior gateway ledger SHA-256:
  `bfe032d9ad9d4a52de3b2c8843e6d3414f5ea1889a00e7c0f0fc5739af6b81c4`.
- Frozen scheduler-input manifest SHA-256:
  `5ba79e9fdb7309297096236abe45312a6eade79aac476a7adae59cc5f6f43843`.
- Accepted AIBuildAI candidate SHA-256: `NONE` (primary and rescue emitted no candidate).
- Controlled bridge algorithm SHA-256:
  `928b74e3d0a2c540171ca6b08d9fba9f18664958ecb92145456628dd91d69591`.
- Controlled bridge manifest SHA-256:
  `63509299150d3cfd03a88c892e7925a942c719e19761123cce72ecbf8528a6d9`.
- One-shot DataMaster/Sarvam loader SHA-256: `NONE` (invalid structured response; no retry).
- Bounded released-tree compatibility loader SHA-256:
  `235f86bfe67f9081f00a5f69131afab1ce762f088d8d5368821208fc555ef472`.
- Bounded released-tree loader manifest SHA-256:
  `ca2f0fc17f142077650bb56bc905b4ec263e450380ffc0ac6298443c6a8b0f71`.
- Controlled-bridge grid file SHA-256:
  `12877d745cab9108196aa4a3724ba862ade0f3607e9dad4592514f6d3b2f17b2`.
- Controlled-bridge scientific-spec SHA-256:
  `b16e922888fe6207a9c9f7c32238b892333e2899642ce0221bc566793e23adc3`.
- Released-tree compatibility runner SHA-256:
  `9b8284fe0e009b1caaf28783ea62c855577a7a6ac8cfc0d5b95bda1719c0385d`.
- Released DataMaster UCT SHA-256:
  `5242133026cf5e407d5a29c2a5ed7649d5bc47406f1684954d856364152bd123`.
- Unified-memory post-bridge terminal event SHA-256:
  `8fbe5ad93080e7ff58a07005dbfdccbf65e48ed70eaab0935a927c765b08f0ac`.
- Gateway package freeze SHA-256:
  `9abdacd014e60703775efe009ea1e01bae7b6c632769bb2d4f0fb0a0711cc736`.
- Initial pilot-wide budget-profile registry SHA-256:
  `5bf27b2fa2dd8485bc1456b7de9189f6f00c35456c5f30698f9a9bb426641212`.
- Amended post-primary-failure budget-profile registry SHA-256:
  `c3eda404d41592145a8cad59b7219abb9c110906c34f96e90c9edb5db93f6b4d`.
- Artifact-rescue prompt SHA-256:
  `b9b7d450ae03c64baded5063a89dc42dd64c42f4e384eaa5cedfeb268514b0a7`.
- Initial product filesystem-sandbox wrapper SHA-256:
  `9c81668859a6387eda417fd97157002652d4bec942ce4fa2d9476476b75a75a5`.
- Current product filesystem-sandbox wrapper SHA-256:
  `7c7de101157125b03b8e4904b64596b616b9f5102fe03ba213e22e988ec558e1`.
- Sarvam chat transport-contract SHA-256:
  `7b9021c6d95799076345ee566ee2fb57a5dc77b9ce5e18b7c2d17f147f48235a`.
- Sarvam source OpenAPI retrieval SHA-256:
  `b5a28d65b60aa202e8bbafc6b0a6c04c29c77185315c2a68db2c75ac14574841`.
- Unified scheduler default configuration SHA-256:
  `b0785cf6388cee50a89160a17c434d7c6f9af5827773ad7322fa00af74dcc3da`.
- DataMaster reference-contract evidence SHA-256:
  `ccc56a08812c8d9fb806252c9a626f5b68b149777e6400912e829ebafdae3be0`.

## STOP 1 smoke outcome

The only canonical cell run so far is `anchor × D0_baseline × seed 0`. It completed five-fold OOF
evaluation at log loss `0.694202836902117` in 31.345 wall seconds and 31.335 CPU seconds, with
291.574 MiB peak RSS. The OOF array is 19,579 × 3, finite, normalized, class ordered, and hashes to
`e2d19d4766e319c0bc0325fe5996d8fb7eeba79f31b2177dd26c59aeb432efbf`. A second invocation
validated and skipped the cell with all five artifacts byte-identical. The independently validated
unified observation is `obs_35f09f442c5df1dc1d5fbc090085397a111daf522e2109049e8a5523850fc409`;
the memory chain has 21 events, zero orphans, and terminal hash
`cd6b06cf0e06ca6301f8d08f8eed5e4beac2a1dab4b955610fca28446db9563b`.

The full suite passes 132 tests; an exact-value scan of 1,043 project files found zero matches for
either rotated credential and no provider process remained. The complete audit is frozen in
`artifacts/frozen/spooky_anchor_d0_seed0_smoke.manifest.json`, SHA-256
`8867bd34795575896b762e6f3fafc0211c61d4c64b070e5132e41385eacc19eb`. Mohan explicitly authorized
completion after reviewing this status; STOP 1 opened at `2026-07-11T03:59:15Z` for five CPU workers
on the canonical D0-D3 matrix only. Authorization manifest SHA-256 is
`ebb0a074e7e83947a7ee329a36a753c65e4046c30f6be6dd47fe5ae63c73f3bb`; D4-D6 remain unauthorized.

## Amendments

- 2026-07-11, scope recording before analysis and without changing any Spooky cell: the user had
  already reported that Detecting Insults in Social Commentary was unavailable and explicitly
  approved proceeding without it. H5 is therefore `not_estimable_source_unavailable`, not supported,
  rejected, or silently dropped. The synthetic Insults fixture remains test-only and cannot enter a
  professor-facing metric. No post-outcome replacement control is promoted into the canonical study;
  a future accessible negative-control task requires a new preregistration.

- 2026-07-10, after the one-shot DataMaster/Sarvam planner but before any canonical model cell: the
  only allowed call exhausted its 500-token completion ceiling and returned invalid JSON. The
  collector created no loader and its profile is permanently exhausted. This failure is retained in
  DataMaster task-success/cost reporting and is not manually repaired. The separately preregistered
  released-tree compatibility profile remains available for the bounded red/black structural run;
  deterministic D1/D2/D3 states remain the no-LLM data baselines.
- 2026-07-10, after the separately labeled rescue failed but before any canonical model cell or real
  DataMaster call: froze both AIBuildAI product attempts as failed/censored; no more product profile
  will be added. To execute the data-edge and scheduler mechanism tests without inventing product
  output, admitted a controlled plugin exactly matching the already-preregistered `tfidf_lr` row.
  Its manifest role is `controlled_bridge_algorithm`; reports must use that name and cannot label its
  score AIBuildAI performance. The fixed-row D0/D1/D3/DataMaster analysis therefore becomes a
  controlled data ablation, while system `A` is compared by task-success/failure, calls, tokens, INR,
  wall time, and candidate count. No metric or model outcome informed the fallback because no model
  cell had run.
- 2026-07-10, after the primary AIBuildAI product attempt failed but before any candidate or canonical
  model cell: the repaired run consumed all 35 predeclared attempts, including 33 schema-valid Sarvam
  responses, yet remained at manager step zero and emitted no candidate. It also attempted writes
  outside the product run directory. The primary outcome is frozen as failure/censoring and will not
  be replaced. To keep the separately evaluated integration executable, allocated INR 4.8 from the
  existing INR 5 contingency to a new eight-attempt artifact-rescue profile, leaving the global INR
  100 ceiling unchanged and INR 0.2 unallocated. The rescue is separately named and uses a frozen
  no-install prompt plus an enforced Linux Landlock write allowlist with per-run HOME/TMPDIR/cache.
  Its candidate, if any, may seed downstream `SEQ`/`U` bridge experiments but is never reported as
  the primary `A` success. No score informed this amendment because no candidate/model cell existed.
- 2026-07-10, after two live transport rejections but before any successful AIBuildAI model output,
  accepted candidate, or canonical model cell: the initial AIBuildAI run sent two LiteLLM-translated
  requests that Sarvam rejected with HTTP 400. Both the product manifest and durable ledger prove
  zero provider usage, zero manager input/output tokens, and zero candidate. A zero-cost exact mock
  replay plus the official Sarvam OpenAPI schema identified two transport-only mismatches: text-block
  arrays where Sarvam requires string message content, and the undocumented `stream_options` field.
  Froze a content-preserving text-only flattening rule and removal of that single field; unsupported
  content/fields now fail before reservation. A used profile may resume only when the exact parent
  manifest and ledger contain exclusively HTTP-400 `upstream_error` entries with no usage. The two
  conservative worst-case charges remain in the pilot ledger. This infrastructure correction changes
  no prompt, model, candidate count, scientific outcome, budget cap, or evaluation rule and cannot be
  invoked after any model output.
- 2026-07-10, after frozen configuration-only priors but before any model cell: 30/30 real Sarvam
  priors completed on their first attempt. Three nonbaseline records returned a schema-valid zero
  expected cost; all five deterministic D0 records are also zero by definition. Froze one outcome-
  independent admission rule for all eight cells: use the same algorithm row's median positive prior
  cost, falling back to the global positive-prior median only if a row has none. The resulting
  scheduler-input manifest is byte-exact on regeneration. No measured loss, model timing, or hidden
  cell informed this operational correction.
- 2026-07-10, before any real provider call: converted the documented INR 100 pilot cap into an
  executable pilot-wide lock and exact live-profile allowlist. The prior collector now accepts only
  its localhost profile and never receives the paid key. Exact two-hop mock rehearsal finalized all
  30 priors through 30 budgeted attempts; changing hidden provider traffic or any profile ceiling is
  rejected. This security amendment changes no scientific outcome or prompt content.
- 2026-07-10, after canonical acquisition but before any model cell or real Sarvam call: the first
  ordinary stratified fold manifest triggered the preregistered duplicate gate because one same-label
  normalized duplicate pair (two EAP rows) landed in folds 0 and 4. Rejected the option to waive the
  leak. Amended fold construction to deterministic `StratifiedGroupKFold` with normalized-text hashes
  as groups, preserving class stratification while ensuring duplicates never cross folds. The invalid
  first fold pin is archived; no score or model outcome existed to inform this correction.
- 2026-07-10, before any canonical-data cell or real provider call: clarified that the previously
  frozen exact-product comparison is a fixed-algorithm causal ablation, not the complete integrated
  “after.” The final target is the external unified online scheduler over typed AIBuildAI model,
  DataMaster data, and interaction edges defined in `docs/final-unified-system-plan.md`. Added the
  matched AIBuildAI-only, DataMaster-only, sequential, naive-alternating, unified, and exhaustive
  system comparison; a ₹100 global pilot ceiling; real bounded DataMaster red/black execution; and a
  separately evaluated live-online loop. No outcome informed this clarification because no real
  provider call or canonical-data cell existed. Existing fixed-row hypotheses and metrics remain
  unchanged and become one preregistered ablation of the larger system.
- 2026-07-10, before any real-data cell or real Sarvam call: expanded the already approved
  AIBuildAI/DataMaster artifact-adapter and Insults negative-control plan into executable hash-pinned
  contracts; froze separate product/data-agent budgets and the exact before/after definition. This
  changes no measured outcome because none exists.
- 2026-07-10, before any real provider call: exact AIBuildAI V1 mock traffic showed two initial
  streamed calls, a requested 32,000-token allowance, and 22 manager/workflow tools. Froze an audited
  clamp to 4,096 tokens. Increased the product attempt guard from 12 to 35 and its mechanically
  corresponding worst-case INR reserve from 8 to 21 so three bounded sub-agents can complete tool
  turns. Aggregate study worst case remains below INR 40; no result informed this amendment.
