#!/usr/bin/env python3
"""Write and verify a CLI endpoint profile (no key is stored).

Examples:
  python configure_advisor_endpoint.py --backend kimi_code \
    --base-url http://127.0.0.1:8289/v1 --model Qwen3.8-Flash-Next-FP8 \
    --api-key-env INC_ADVISOR_API_KEY --out ~/.config/inc-quantization/advisor.json
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inc_auto_quant.advisor.endpoint import CliEndpointProfile  # noqa: E402


def probe(base_url: str, api_key_env: str | None) -> dict:
    request = urllib.request.Request(base_url.rstrip("/") + "/models")
    if api_key_env and os.environ.get(api_key_env):
        request.add_header("Authorization", f"Bearer {os.environ[api_key_env]}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read(1024 * 1024)
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"endpoint probe failed: {exc}")
    try:
        payload = json.loads(data)
    except ValueError as exc:
        raise SystemExit(f"endpoint did not return JSON: {exc}")
    if not isinstance(payload, dict) or "data" not in payload:
        raise SystemExit("endpoint /v1/models response has no data list")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=["codex", "copilot_cli", "kimi_code"])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env")
    parser.add_argument("--wire-api", default="responses", choices=["responses", "completions"])
    parser.add_argument("--provider-type", default="openai", choices=["openai", "openai_responses", "anthropic"])
    parser.add_argument("--max-context-size", type=int, default=262144)
    parser.add_argument("--effort")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    profile = CliEndpointProfile(
        backend=args.backend,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        wire_api=args.wire_api,
        provider_type=args.provider_type,
        max_context_size=args.max_context_size,
        effort=args.effort,
    )
    payload = probe(args.base_url, args.api_key_env)
    names = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
    print(f"endpoint ok; models={len(names)}; target={args.model}")
    if args.dry_run:
        display = profile.to_dict()
        # api_key_env stores only the environment-variable NAME, not the key value.
        # Rewrite the field so it cannot be misread as a credential in logs.
        if display.get("api_key_env"):
            display = dict(display, api_key_env=f"<env:{display['api_key_env']}>")
        print(json.dumps(display, indent=2, sort_keys=True))
        return
    out = args.out or Path.home() / ".config" / "inc-quantization" / "advisor.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out.chmod(0o600)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
