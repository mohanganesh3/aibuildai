# Secret and paid-service policy

- Never commit or persist API keys, passwords, cookies, Kaggle credentials, or SSH credentials.
- Sarvam is the only authorized paid-capable API for this pilot.
- Maximum protocol usage: 35 successfully cached prior requests; retry attempts must be bounded.
- User-authorized account-balance ceiling: INR 950. This is a ceiling, not a spending target.
- Do not include secrets in command-line arguments, tmux commands, `RUNLOG.md`, crash traces, or
  saved HTTP response bodies.
- Load secrets only into process environment at the moment of use. Redact headers and request
  metadata before logging. Stop on authentication ambiguity, unexpected billing, or repeated
  malformed responses.
- Rotate the supplied Sarvam key after the experiment because it was shared in a chat transcript.

