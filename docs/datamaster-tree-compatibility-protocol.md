# Bounded released-DataMaster red/black compatibility protocol

Status: frozen before the compatibility profile makes any provider call and before any canonical
model cell.

This run is deliberately narrower than a full DataMaster benchmark execution. The released Spooky
configuration assumes the MLE-Bench prepared-data layout, a grading server, a large dependency set,
and up to 150 search steps. The pilot instead verifies the exact released tree/edge contract against
the canonical data and immutable judge already frozen in this repository.

## Released code pins

- DataMaster commit: `bdecba346277bdad43c63e5003d4f9fe13689803`.
- UCT source SHA-256: `5242133026cf5e407d5a29c2a5ed7649d5bc47406f1684954d856364152bd123`.
- Black experiment SHA-256: `da41a797880d21d680559bf482d40ca5d5e8e12b0ff77e41751bd62afef3e0f5`.
- Red experiment SHA-256: `8a513d123013996e28c3a9ed152abef489c6d46a2aa96dffef23a66922f45f63`.
- Black system-prompt SHA-256: `68cd8e0d8c02e528b8baa72a64f57446e9dbe8cade1e4a9c134c04e320a2e26f`.
- Red system-prompt SHA-256: `c0bd49d1e82c5c9595943a3eb5b6fcffb6ff34270230ecfef70a000b5af13555`.
- Compatibility runner SHA-256: `9b8284fe0e009b1caaf28783ea62c855577a7a6ac8cfc0d5b95bda1719c0385d`.

The runner loads the released `UCTNode`, `UCTSearchConfig`, `UCTDecayConfig`, and
`UCTSearchManager` directly from the pinned UCT source. Deterministic node identities yield one
initial node plus one red and one black child. The released UCT heap selects `red`, then `black` when
both unvisited nodes tie.

## Provider and gate contract

- Profile: `datamaster-spooky-tree-v1` (outer safety ceiling: 33 attempts, INR 19, 3,000 completion
  tokens per attempt).
- Executable runner ceiling: exactly one call per selected node, two calls total, zero retries.
- Each request asks for at most 1,200 completion tokens and contains task/configuration hashes only;
  it contains no row values, validation/test outcomes, or unobserved score.
- Frozen red request SHA-256:
  `590cb0adb0e1cbb0cb5c7df9c9bfd09f585743f82a273067c29c6d407afddf54`.
- Frozen black request SHA-256:
  `a3d3b22e94354d9d53bb63a41074c54726bae06c96300b4565606e64426a9c34`.

The external-data rules/license gate is closed. The red schema permits only `abstain`,
`gate_status=closed`, and `source_kind=none`; it cannot name, search, or download a source. The black
schema chooses one operation from the trusted in-place catalog: clean/deduplicate, conservative
length filtering, minority oversampling, or within-label concatenation.

Only after both structured responses validate does the runner materialize the black loader through
the audited catalog and run the loader AST contract. A partial/invalid response creates no admitted
loader and cannot be retried under the same cache/profile. Later cell evaluation belongs to the
immutable pilot judge, not to the LLM or released grading server.

## Claim boundary

Success proves a real, hash-pinned released UCT red/black compatibility path and separated loader
artifact. It does not prove full DataMaster task performance, reproduce its 75-task paper results, or
exercise external-data retrieval. Failure remains a measured compatibility failure; deterministic
D1/D2/D3 states remain the no-LLM data baselines.

## Recorded outcome

The frozen run completed both provider calls once, in the released heap's deterministic
`red -> black` order. The red node returned the required closed-gate abstention and named no source.
The black node selected `clean_dedup`, materialized only the audited in-place Unicode/whitespace
normalization plus exact same-label deduplication, and passed the loader AST and ancestry contracts.

- Profile: `datamaster-spooky-tree-v1` (consumed; do not replay).
- Provider usage: 642 prompt tokens, 299 completion tokens, 941 total tokens; INR 0.007352.
- Loader SHA-256: `235f86bfe67f9081f00a5f69131afab1ce762f088d8d5368821208fc555ef472`.
- Loader-manifest SHA-256:
  `ca2f0fc17f142077650bb56bc905b4ec263e450380ffc0ac6298443c6a8b0f71`.
- Cache SHA-256: `3723f2c077e1ab0d789eea8b895a6b80653107c2960904ae64a18c244aaaa53d`.
- Gateway-ledger SHA-256:
  `bd41dffe4803c867b6111e4b21846245a5d3da8181cc15bde155e65daeffd629`.

This is positive compatibility evidence for the released red/black tree contract and a real
separated data artifact. It remains deliberately distinct from a reproduction of DataMaster's full
search, grading-server protocol, or published benchmark table.
