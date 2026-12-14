# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

#!/usr/bin/env python3
"""
superbrain-client.py — Route all local + cloud AI API calls through superbrain.

Usage:
  python superbrain-client.py --issue "Plan a product launch" --provider local --model qwen3.5-9b
  python superbrain-client.py --issue "Summarize this" --provider nvidia --model nvidia/nemotron --cloud-api-key YOUR_KEY
  python superbrain-client.py --issue "Explain quantum" --provider openai --model gpt-4 --cloud-api-key YOUR_KEY

Env vars:
  SUPERBRAIN_URL        Default http://127.0.0.1:8765
  CLOUD_API_KEY         Default cloud API key (used if --cloud-api-key not given)
  HERMES_SUPERBRAIN_DEV_MODE  Set to 1 to bypass license checks for testing
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


DEFAULT_URL = os.getenv("SUPERBRAIN_URL", "http://127.0.0.1:8765")


def call_superbrain(
    url: str,
    issue: str,
    provider: str,
    model: str,
    cloud_api_key: str | None = None,
    max_tokens: int = 500,
    temperature: float = 0.7,
    base_url: str | None = None,
    timeout: int = 60,
) -> dict:
    """Send a decompose request to superbrain API server."""
    body: dict = {
        "issue": issue,
        "provider": provider,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    if cloud_api_key:
        body["cloud_api_key"] = cloud_api_key
    if base_url:
        body["base_url"] = base_url

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/decompose",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        return {"error": f"HTTP {exc.code}", "detail": err_body}
    except Exception as exc:
        return {"error": str(exc)}


def health_check(url: str, timeout: int = 10) -> dict:
    """Check if superbrain API server is running."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Route local + cloud AI API calls through superbrain"
    )
    parser.add_argument("--issue", required=True, help="The issue/prompt to send")
    parser.add_argument(
        "--provider",
        default="local",
        help="local | openai | deepseek | nvidia | xai | mistral | anthropic | gemini | cohere | generic",
    )
    parser.add_argument("--model", default="qwen3.5-9b", help="Model name")
    parser.add_argument("--cloud-api-key", default=None, help="Cloud API key (or set CLOUD_API_KEY env)")
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--base-url", default=None, help="For 'generic' provider: OpenAI-compatible base URL")
    parser.add_argument("--url", default=DEFAULT_URL, help="superbrain API server URL")
    parser.add_argument("--json", action="store_true", help="Output raw JSON only")
    parser.add_argument("--health", action="store_true", help="Check server health and exit")

    args = parser.parse_args()

    if args.health:
        result = health_check(args.url)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(json.dumps(result, indent=2))
        return

    cloud_key = args.cloud_api_key or os.getenv("CLOUD_API_KEY", "")

    result = call_superbrain(
        url=args.url,
        issue=args.issue,
        provider=args.provider,
        model=args.model,
        cloud_api_key=cloud_key or None,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        base_url=args.base_url,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    if "error" in result:
        print(f"Error: {result['error']}", file=sys.stderr)
        if "detail" in result:
            print(f"  {result['detail']}", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print(f"Routing: {result.get('routing', '?')} | Provider: {result.get('provider', '?')}")
    print(f"Model: {result.get('model', '?')}")
    print(f"Tokens saved: {result.get('saved_tokens', 0)}")
    print("=" * 60)

    result_data = result.get("result", {})
    if isinstance(result_data, dict):
        if "final_answer" in result_data:
            print(result_data["final_answer"])
        elif "message" in result_data:
            print(result_data["message"])
        elif "content" in result_data:
            print(result_data["content"])
        else:
            print(json.dumps(result_data, indent=2))
    else:
        print(result_data)


if __name__ == "__main__":
    main()
