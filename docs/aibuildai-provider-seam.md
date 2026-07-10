# AIBuildAI provider and adapter seam audit

Checked on 2026-07-10 before any model request.

## Public-source boundary

The pinned AI-Build-AI repository contains documentation and example task artifacts, not the engine
source. Its README documents V2.5 Max as a subscription-gated Linux binary with Anthropic or
DeepSeek model providers. V1 is free but documents Anthropic only.

## V2.5.5 binary evidence

The official release URL in the pinned README produced:

- archive: `aibuildai-linux-x86_64.tar.gz`;
- SHA-256: `02bdf1959ebe4c9dbecfa6d44fa7c37e482c346b6ef9d867a1d097441a7deb16`;
- reported version: `aibuildai v2.5.5`;
- isolated account state: `Not signed in`.

`aibuildai config` exposes `llm.model`, role routing, a `backend: claude` field, search/budget fields,
and plugin/MCP maps. It exposes no base URL or generic provider field. Static strings in the official
binary nevertheless document the following runtime behavior:

- an explicit `AIBUILDAI_BASE_URL` wins;
- it is mapped into an Anthropic-compatible base URL;
- `AIBUILDAI_API_KEY` is passed through as Anthropic authentication;
- bare `deepseek-*` model IDs otherwise select DeepSeek's Anthropic-compatible endpoint.

This is a legitimate gateway seam, not engine source access. It does not make Sarvam directly
compatible: Sarvam exposes OpenAI-compatible `/v1/chat/completions`, whereas the AIBuildAI/Claude
backend expects Anthropic-compatible `/v1/messages` semantics, including streaming tool blocks.

## Safe comparison path

1. Prefer an audited local Anthropic-format gateway that translates to Sarvam's documented OpenAI
   chat/tool interface. Anthropic's official Claude Code gateway guide identifies an Anthropic-format
   LiteLLM endpoint as a supported integration pattern, while warning that LiteLLM is third-party.
2. Pin the gateway version in an isolated environment; bind only to localhost.
3. Keep the rotated Sarvam key only in gateway process memory. AIBuildAI receives a local dummy
   gateway credential, never the Sarvam key.
4. Enforce request, output-token, and INR ceilings at the gateway before a product smoke.
5. First validate text, streaming, and tool-call translation with mocked upstream responses, then a
   one-request Sarvam smoke, then an AIBuildAI run with a very small turn/budget limit.
6. V2.5 requires a user-owned active login. If unavailable, inspect the documented free V1 release;
   never bypass subscription checks.

Any result must state the exact AIBuildAI version, login/plan status, gateway, Sarvam model, budgets,
and whether the run completed. A public product result is never inferred from the score-matrix
prototype.

## V1.0.2 fallback evidence

The official free-release URL produced archive SHA-256
`ea1c27e19dedeb85a65fe40749f3e51d5318ca0c45b2e4edcccf4429ad07bc79` and reports
`aibuildai v1.0.2`. Its CLI requires no product login, accepts an Anthropic model ID, exposes
`--max-agent-calls`, per-agent/pipeline minute budgets, allowed manager actions, and retry limits.
This is the preferred bounded product baseline if the Anthropic-format gateway passes text,
streaming, and tool-use contract tests. It will be labeled V1.0.2, not current V2.5 performance.

The compatibility environment pins `litellm[proxy]==1.91.1`; its complete remote freeze has SHA-256
`9abdacd014e60703775efe009ea1e01bae7b6c632769bb2d4f0fb0a0711cc736`. The installed gateway must set
`LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES=1`; without it, LiteLLM 1.91.1 routes
Anthropic messages to an OpenAI Responses endpoint that Sarvam does not expose. Retries are zero.

The tracked stack is:

`AIBuildAI -> 127.0.0.1 LiteLLM /v1/messages -> 127.0.0.1 budget forwarder -> Sarvam /v1/chat/completions`.

Mock contract tests now cover nonstreaming text, SSE text, nonstreaming tools, streaming tool input,
authentication, audited output-token clamping, attempt exhaustion, INR exhaustion, final-stream usage, and
ledger redaction. An exact launcher rehearsal on `iiitsgpu` returned a valid Anthropic message and
recorded one mock attempt with provider usage; no paid API was contacted.

The forwarder freezes `sarvam-105b`, `reasoning_effort=null`, `n=1`, a per-run output ceiling, and
the official 128K context limit. Before each attempt it reserves the entire context at ₹4/M input
tokens and the full completion ceiling at ₹16/M output tokens. On a successful response it replaces
the reservation with reported usage (including the ₹2.5/M cached-input rate); on missing usage,
transport failure, or upstream error it retains the full reservation. These rates and Sarvam's final
stream usage chunk were rechecked against the official documentation on 2026-07-10:

- https://docs.sarvam.ai/api-reference-docs/pricing
- https://docs.sarvam.ai/api-reference-docs/chat/chat-completions
- https://docs.sarvam.ai/api-reference-docs/api-guides-tutorials/chat-completion/overview

The launcher permits only that official HTTPS origin or an explicitly enabled localhost mock. A live
start requires a rotated key in process memory and the separate rotation acknowledgement. Runtime
local credentials are mode-600, ignored, and removed at shutdown; the Sarvam key is never written.
For official traffic, `configs/sarvam_budget_profiles.json` is mandatory. A shared pilot lock scans
all exact-profile ledgers before every reservation and enforces the group allocations plus the INR
100 global cap. An unlisted profile, a changed attempt/token/INR limit, or an incompatible ledger is
rejected before upstream network I/O. The prior and DataMaster collectors receive only the local
forwarder credential and verify the active profile ID.

## Live transport correction

The first live AIBuildAI V1.0.2 launch on 2026-07-10 produced two HTTP-400 upstream rejections and no
provider usage, manager tokens, or candidate. An exact localhost replay showed LiteLLM's translated
OpenAI payload used content-block arrays and `stream_options`. Sarvam's official OpenAPI snapshot at
`https://docs.sarvam.ai/openapi.json` (retrieval SHA-256
`b5a28d65b60aa202e8bbafc6b0a6c04c29c77185315c2a68db2c75ac14574841`) specifies string content
for system/user/tool messages and contains no `stream_options` field.

The forwarder now applies the minimal compatibility transform before reservation: text-only block
lists are joined with two newlines, `stream_options` is removed, and all non-text content or fields
outside the frozen provider schema are rejected locally. The tracked contract is
`configs/sarvam_chat_transport_contract.json`; its SHA-256 is
`7b9021c6d95799076345ee566ee2fb57a5dc77b9ce5e18b7c2d17f147f48235a`. A three-call mock replay
confirmed documented field shapes for both the tool-free manager request and the 22-tool agent
request. The product runner's infrastructure-resume path is fail-closed: it requires an exact parent
manifest/ledger proving every prior call was an HTTP-400 upstream error with no usage, and refuses
resume after any generated token or candidate.

## Product filesystem boundary

The schema-correct primary run later showed that an AIBuildAI-managed agent can invoke Bash outside
the requested artifact directory: it created a temporary environment and appended one shell-profile
line while trying to provision packages. Both changes were detected, exactly reversed, and retained
as failure evidence. The primary run exhausted its 35-attempt ceiling with no candidate.

All later product execution is wrapped by `scripts/run_fs_sandbox.py`, an unprivileged Linux Landlock
write allowlist inherited by every child. Reads remain available, but creation, removal, rename,
truncation, and file writes are allowed only beneath one unique run root. HOME, TMPDIR, and XDG cache
also point inside that root; package indexes are disabled. A kernel integration test proves a child
can write the allowed directory and receives `PermissionError` for a sibling. The rescue instruction
also forbids environment/package setup and names the existing project Python for its tiny contract
check. This rescue is a separately labeled bridge-artifact attempt, not a revision of the failed
primary product result.
