# Unified scheduler and matched-system protocol

Status: frozen before any canonical model cell or real Sarvam request.

Default configuration SHA-256:
`b0785cf6388cee50a89160a17c434d7c6f9af5827773ad7322fa00af74dcc3da`.

This document makes the online mechanism and the seven system labels executable rather than leaving
them as narrative names. The implementation is `src/unified_scheduler.py`; the common atomic judge
boundary is `src/unified_executor.py`.

## Information boundary

The scheduler receives only:

- ordered algorithm-state and data-state IDs;
- the anchor and baseline IDs;
- completed/failed observations already revealed to this run;
- its attempted action IDs and observed accumulated cost;
- pre-outcome action gain/cost estimates and their prior hash;
- the frozen budget, gates, and scheduler constants.

It never receives a measured mapping for an unobserved cell or its actual cost. The offline replay
environment owns those mappings and reads one entry only after a decision returns an action ID.
Actual cost becomes legal information after that action completes. Held-out/oracle outcomes may be
joined later for evaluation columns but are never part of `SchedulerView`.

## Typed action pool and phases

For `A` algorithm states and `D` data states, U's finite pilot pool has:

- `A - 1` model edges from `(anchor, D0)` to every other algorithm on D0;
- `D - 1` data edges from `(anchor, D0)` to every other data state on the anchor;
- `(A - 1)(D - 1)` interaction confirmations.

U must complete the `A + D - 1` cell cross before an interaction is eligible. The scheduler chooses
the order of the typed model and data edges within that cross; it may not omit them. An interaction
also requires its row-D0 and anchor-column parents to be complete. A failed parent therefore cannot
silently unlock its children. External or otherwise gated actions require explicit `approved: true`.

## Frozen PUCT-style score

All quantities below are computed from the current view. Let `m` be the median frozen expected cost
over the action pool and `c_hat = expected_cost / m`.

For an interaction `(i,j)`, the uncorrected additive prediction is

`L_hat(i,j) = L(i,D0) + L(anchor,j) - L(anchor,D0)`.

The prediction is corrected by the mean observed residual in row `i`, or by the global observed
interaction-residual mean when the row has no observation. Cross actions without a complete
additive basis use their frozen expected gain. Residual uncertainty is the row RMSE when at least two
row residuals exist, otherwise the global RMSE; with no residual it is 0.01 log loss. It is never
smaller than epsilon, 0.002.

The completion component is

`C = predicted_gain / (0.01 * c_hat)`.

Parent groups are `model:<source data>`, `data:<source algorithm>`, and
`interaction:<target algorithm>`. An observed parent reward is its revealed improvement over the
legal source/reference cell, divided by 0.01 and by `actual_cost / m`. A failed action contributes
`-1`. Let `Q` be the parent mean, `n` its visits, and `N` all action visits. Exploitation is `C` for
an unvisited parent and `(C + Q)/2` otherwise.

Frozen Sarvam percentage gains are converted to absolute log-loss gain only from the already
observed same-row D0 loss (or the already observed legal source/root while the cross is incomplete).
No unobserved baseline is read. Non-positive predicted costs are replaced pre-outcome by the median
positive prior cost in the same algorithm row; the global positive median is used only if that row
has none. Frozen prior mass `P` is a temperature-0.75 softmax of standardized
`converted_expected_gain / admitted_expected_cost` over currently eligible actions. The final score is

`score = exploitation + 1.2 * P * sqrt(1 + N)/(1 + n)
         + 0.25 * uncertainty/(0.01 * c_hat * sqrt(1 + n))`.

Ties within `1e-12` are resolved by a SHA-256 of the run ID, step, view hash, tied IDs, and seed
20260710. This makes resume/replay byte-deterministic without process RNG state. Every candidate,
including rejected candidates, records eligibility, rejection reason, completion estimate,
uncertainty, prior mass, parent Q/visits, every score component, and selection status.

## Stop rules

The selector stops on explicit gate, three revealed failures/censors, exhausted legal actions, or
when no frozen expected cost fits the remaining budget. The optional live-only confidence heuristic
requires at least four interactions and stops when the most optimistic remaining 95% residual bound
cannot improve the best observed loss by more than epsilon. It is disabled for complete offline
regret-cost curves and is reported as a heuristic, not a calibrated statistical guarantee.

## Exact matched systems

All systems use the same frozen cells, judge, and cost identities. The caller-supplied anchor is the
predeclared fixed algorithm for D.

| ID | Executable rule |
|---|---|
| `C0` | Evaluate only `(anchor,D0)`; no search action. |
| `A` | Evaluate every frozen model edge on D0 in proposal order; no data edge. |
| `D` | Hold the supplied anchor algorithm fixed and evaluate every data edge in proposal order. |
| `SEQ` | Finish A, select the lowest observed D0 loss (frozen order breaks ties), then evaluate every data edge on only that algorithm. |
| `ALT` | Alternate model/data one-axis moves. At each step select the first reachable unobserved cell in frozen state order; do not use scores, completion, or priors. If the desired edge type is unavailable, use the other type. |
| `U` | Complete the typed cross, then use the frozen PUCT-style rule for interactions. |
| `X` | Measure every frozen cell once in cross-then-interaction order. This is an evaluation oracle, never a deployable search policy. |

SEQ's algorithm choice may inspect only completed D0 observations. ALT's order depends only on graph
reachability and frozen state order. X's order is predetermined. These structural separations are
covered by adversarial hidden-outcome tests.

## Atomic execution and resume

`UnifiedEdgeExecutor` loads registered target states, revalidates task identity and any
`file_hash_bound` artifact, and acquires a nonblocking per-cell OS lock. A plugin returns a finite
metric, nonempty OOF bytes, and required process-CPU/wall/RSS costs. OOF and canonical result
manifests publish as one atomic directory, then a path-independent `CellObservation` is registered.
The same cell reached through a different edge reuses the result.

Evaluator failures register only the exception class and a hash of the body; raw bodies are not
stored. A failed cell is not retried without explicit authorization. If a process dies, the kernel
releases its lock. If it dies after artifact publication but before memory registration, the next
worker validates and registers the published result without invoking the evaluator again.

## Claim boundary

Passing synthetic no-oracle, resume, and matched-system tests establishes executable semantics and
mechanical isolation. It does not establish that U improves quality or efficiency. Those are H3/H4
outcomes and must come only from the frozen real matrices and bounded live demonstration.
