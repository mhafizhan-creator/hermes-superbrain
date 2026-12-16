# Hermes Plugin: reasoning (context engine)

Wires the FreeReasoningBrain stack into the Hermes Agent toolset as a
**context-engine plugin**. One plugin, two tools, real compression retained.

## What it exposes

| Tool | Purpose |
|------|---------|
| `reason` | Claude Fable + ChatGPT Astra mixture reasoning (local LM Studio preferred, cloud `CLOUD_API_KEY` fallback, offline trace last). Effort levels, interleaved think-tool-think loops, self-verification with re-attack, Astra latent refinement, chained signatures. |
| `execute_python` | Restricted sandbox: AST-validated, allowlisted stdlib imports only (no `os`/`subprocess`/network/file escape), subprocess isolation, audit-logged, 30s default timeout (1-120s per call). |

## Design

- `ReasoningEnginePlugin` **subclasses the built-in `ContextCompressor`** — the
  compression lifecycle (thresholds, `update_model`, summarization) is inherited
  unchanged. Activating this engine does **not** disable compression.
  (An earlier no-op-compressor draft would have silently disabled it — do not
  reintroduce `should_compress → False`.)
- Tools are exposed via the standard `ContextEngine.get_tool_schemas()` /
  `handle_tool_call()` hooks; the host injects them when the `context_engine`
  toolset is enabled for the platform.
- `clone_for_agent()` deep-copies compressor state; the reasoning engine and
  sandbox are lazily recreated per instance (no shared locks/subprocess state).
- Fail-closed: every tool error returns structured JSON, never fabricated output.
- Sandbox isolation: `subprocess` by default; set `HERMES_SANDBOX_ISOLATION=container`
  once Docker/WSL2 is available.

## Install (on a Hermes machine)

1. Copy `reasoning/` to `$HERMES_HOME/plugins/reasoning/`
   (Windows: `C:\Users\<user>\AppData\Local\hermes\plugins\reasoning\`).
2. Activate — **the config value must match the directory name**:
   ```
   hermes config set context.engine reasoning
   hermes gateway restart
   ```
3. Verify after restart: gateway log shows `Using context engine: reasoning`,
   and the agent toolset contains `reason` + `execute_python`.

## Pitfalls (hit during P1.9, Dec 2026)

- **Name mismatch = silent fallback.** `context.engine` resolving to no plugin
  directory falls back to the built-in compressor with no error. The previous
  install said `reasoning-engine` while the directory was `reasoning` — the
  engine never loaded once.
- **The config value is read at agent init.** Changes need a gateway restart
  (or a new session) to take effect.
- `hermes.exe` may be access-denied from non-interactive shells; the equivalent
  call is `hermes_cli.config.set_config_value("context.engine", "reasoning")`
  from Python with the hermes-agent root on `sys.path`.
- There is a dead stub at `$HERMES_HOME/plugins/context_engine/reasoning/`
  (not scanned by the loader — safe to delete).

## Verification

`tests/hermes_plugin/loader_harness.py` mirrors the gateway's real loader path
(`plugins.context_engine.load_context_engine("reasoning")`) and checks:
discovery, instantiation, compression lifecycle (threshold trigger), tool
schemas, sandbox happy path + security block + structured errors,
`get_status`, and `clone_for_agent`. (Named without the `test_` prefix so
pytest does not collect it — it is a diagnostic script, not a unit test.)

Run (from repo root; hermes-agent root resolved from %HERMES_AGENT_ROOT% or
the default Windows location):
```
python tests/hermes_plugin/loader_harness.py
```
