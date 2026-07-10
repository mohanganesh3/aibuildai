# Secret and paid-service policy

- Never commit or persist API keys, passwords, cookies, Kaggle credentials, or SSH credentials.
- Sarvam is the only authorized paid-capable API for this pilot.
- Maximum protocol usage: 30 intended nonbaseline priors and 35 total HTTP attempts, including
  every retry. D0 priors are deterministic and make no request.
- User-authorized account-balance ceiling: INR 950. This is a ceiling, not a spending target.
- Do not include secrets in command-line arguments, tmux commands, `RUNLOG.md`, crash traces, or
  saved HTTP response bodies.
- Load secrets only into process environment at the moment of use. Redact headers and request
  metadata before logging. Stop on authentication ambiguity, unexpected billing, or repeated
  malformed responses.
- The supplied Sarvam key was exposed in a chat transcript. Rotate it before the first real request;
  never use the exposed value for the experiment.
