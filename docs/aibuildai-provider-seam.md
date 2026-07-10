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
