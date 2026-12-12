---
name: advisor-endpoint
description: Configure DirectOpenAIAdvisor (openai_http) or isolated CLI agent endpoints (codex, copilot_cli, kimi_code) without persisting API secrets.
---

# Advisor Endpoint Configuration

`inc_auto_quant` supports two advisor transport families via `AdvisorProfile`:

1. **`openai_http` (`DirectOpenAIAdvisor`):** Direct zero-dependency HTTP `/v1/chat/completions` calls with JSON Schema `response_format`.
2. **CLI Agent Backends (`codex`, `copilot_cli`, `kimi_code`):** Provisioned into per-invocation isolated home directories using `CliEndpointProfile`.

## Inputs

- `backend`: `openai_http`, `codex`, `copilot_cli`, or `kimi_code`
- `base_url`: endpoint root ending at `/v1` (never `/v1/chat/completions`)
- `model`: served model identifier
- `api_key_env`: **environment variable name** holding the API token (never the raw key string)
- `wire_api`: `responses` (required by modern Codex CLI) or `completions`

## Probing and Writing a CLI Endpoint Profile

```bash
export INC_ADVISOR_API_KEY="sk-..."

python scripts/configure_advisor_endpoint.py \
  --backend codex \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --api-key-env INC_ADVISOR_API_KEY \
  --wire-api responses \
  --out ~/.config/inc-quantization/advisor_profile.json
```

`configure_advisor_endpoint.py` probes `GET <base_url>/models`, serializes only `api_key_env`, and sets file mode `0600`. Pass `--dry-run` to inspect JSON output without writing to disk.

## CLI Isolation Mapping

- **Codex (`codex`):** Writes an isolated `$CODEX_HOME/config.toml` per invocation and runs `codex exec --sandbox read-only`.
- **Copilot CLI (`copilot_cli`):** Injects `COPILOT_PROVIDER_BASE_URL`, `COPILOT_PROVIDER_API_KEY`, `COPILOT_MODEL`, `COPILOT_PROVIDER_WIRE_API`, and `COPILOT_PROVIDER_TYPE` in an isolated `$HOME`; never passes `--allow-all` or `--yolo`.
- **Kimi Code (`kimi_code`):** Writes `[providers.*]` and `[models.*]` into an isolated `$KIMI_CODE_HOME/config.toml` with read-only `--skills-dir`.

## Security & Determinism Rules

- Raw API keys are read from `os.environ[api_key_env]` at request time and redacted from all persisted profiles, HTTP logs, and ATIF v1.6 trajectories. Placing `"api_key"` inside `AdvisorProfile` raises `AdvisorError`.
- Each CLI advisor call runs inside `IsolatedWorkspaceEnvironment`; never point an advisor CLI at the user's global `~/.codex`, `~/.copilot`, or `~/.kimi` directory.
- Changing `backend`, `base_url`, `model`, or `wire_api` alters advisor identity; never reuse cached advice across different endpoint identities.

