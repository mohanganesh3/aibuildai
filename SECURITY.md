# Secret and paid-service policy

- Never commit or persist API keys, passwords, cookies, Kaggle credentials, or SSH credentials.
- Sarvam is the only authorized paid-capable API for this pilot.
- Prior-elicitation usage: 30 intended nonbaseline priors and 35 total HTTP attempts, including
  every retry. D0 priors are deterministic and make no request.
- AIBuildAI and DataMaster compatibility runs use distinct, preregistered ledgers. Before each live
  run, freeze its profile ID, attempt ceiling, output-token ceiling, and INR ceiling. Never merge or
  silently reset an exhausted ledger.
- User-authorized account-balance ceiling: INR 950. This is a ceiling, not a spending target.
- Do not include secrets in command-line arguments, tmux commands, `RUNLOG.md`, crash traces, or
  saved HTTP response bodies.
- Load secrets only into process environment at the moment of use. Redact headers and request
  metadata before logging. Stop on authentication ambiguity, unexpected billing, or repeated
  malformed responses.
- The supplied Sarvam key was exposed in a chat transcript. Rotate it before the first real request;
  never use the exposed value for the experiment.
- The live launcher additionally requires `SARVAM_KEY_ROTATED_AFTER_2026_07_10=YES`; this is a
  fail-closed acknowledgement, not evidence that rotation happened.
- Product calls pass through a localhost budget forwarder. It reserves a worst-case token charge
  before every upstream attempt, counts errors/retries, treats missing usage as fully charged, and
  persists only redacted hashes and accounting metadata. Provider token-count probes are rejected
  locally and never forwarded as paid calls.
- AIBuildAI receives only the mode-600 Anthropic compatibility credential. The direct data agent
  receives only a different localhost budget-forwarder credential. Process-environment tests prove
  LiteLLM lacks `SARVAM_API_KEY`; both runtime files are ignored and removed on clean shutdown.
- The pre-outcome data-agent profile admits exactly one call. It persists a reservation before HTTP,
  stores only the validated structured selection/usage, and refuses automatic replay after a crash,
  gateway error, or invalid response.
