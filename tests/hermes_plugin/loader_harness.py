"""Harness: load the reasoning plugin through Hermes' REAL context-engine loader.

Mirrors what the gateway does at startup:
    plugins.context_engine.load_context_engine("reasoning")
then simulates the host's update_model() configuration and exercises:
- no-op-vs-real compressor behavior (compression must stay ENABLED)
- tool schemas (execute_python + reason)
- execute_python happy path + security block + structured errors
- clone_for_agent
"""
import json
import os
import sys

HERMES_AGENT = os.environ.get(
    "HERMES_AGENT_ROOT",
    os.path.join(os.path.expanduser("~"), "AppData", "Local", "hermes", "hermes-agent"),
)
if HERMES_AGENT not in sys.path:
    sys.path.insert(0, HERMES_AGENT)

failures = []

def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(name)

# 1. Discovery
from plugins.context_engine import discover_context_engines, find_engine_dir, load_context_engine

dirs = discover_context_engines()
names = [n for n, _, _ in dirs]
check("discovery lists 'reasoning'", "reasoning" in names, f"found: {names}")

d = find_engine_dir("reasoning")
check("find_engine_dir('reasoning') resolves", d is not None, str(d))

# 2. Load through the real loader
eng = load_context_engine("reasoning")
check("load_context_engine('reasoning') returns instance", eng is not None)
if eng is None:
    print("FATAL: engine did not load — aborting remaining checks")
    sys.exit(1)

check("engine name", getattr(eng, "name", None) == "reasoning", str(getattr(eng, "name", None)))

# 3. Compressor lifecycle — host simulates configuration via update_model()
eng.update_model(
    model="qwen/qwen4-35b-a3b", context_length=65536,
    base_url="https://integrate.api.nvidia.com/v1", api_key="***",
    provider="nvidia", api_mode="chat_completions",
)
check("context_length configured", eng.context_length == 65536, str(eng.context_length))
check("threshold_tokens derived", eng.threshold_tokens and eng.threshold_tokens > 0, str(eng.threshold_tokens))
check("should_compress() False at zero usage", eng.should_compress() is False)

# compression must NOT be a permanent no-op: above threshold it must trigger.
# (Checked BEFORE the tiny-input compress() test — a structurally impossible
# compression arms a 300s no-op backoff that would mask this.)
eng.update_from_response({"prompt_tokens": 60000, "completion_tokens": 100, "total_tokens": 60100})
try:
    triggered = eng.should_compress()
    check("should_compress() True above threshold", triggered is True, f"got {triggered}")
except Exception as exc:
    check("should_compress() above threshold (no crash)", False, str(exc))

msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
out = eng.compress(msgs)
check("compress() on tiny input returns list", isinstance(out, list) and len(out) >= 1, f"type={type(out).__name__}")

# 4. Tool schemas
schemas = eng.get_tool_schemas()
schema_names = [s.get("name") for s in schemas]
check("execute_python schema present", "execute_python" in schema_names, str(schema_names))
check("reason schema present", "reason" in schema_names, str(schema_names))
ep = next((s for s in schemas if s.get("name") == "execute_python"), {})
check("execute_python requires code", ep.get("parameters", {}).get("required") == ["code"])

# 5. execute_python: happy path
out = json.loads(eng.handle_tool_call("execute_python", {"code": "print(40 + 2)"}))
check("execute_python runs code", out.get("executed") is True and "42" in out.get("stdout", ""), json.dumps(out)[:200])

# 6. execute_python: security — blocked import
out = json.loads(eng.handle_tool_call("execute_python", {"code": "import os; print(os.listdir('.'))"}))
check("execute_python blocks os import", out.get("executed") is not True and out.get("returncode") != 0, json.dumps(out)[:200])

# 7. execute_python: empty code rejected
out = json.loads(eng.handle_tool_call("execute_python", {"code": "   "}))
check("execute_python rejects empty code", "error" in out and out.get("executed") is False, json.dumps(out)[:150])

# 8. Unknown tool -> structured error
out = json.loads(eng.handle_tool_call("nonexistent_tool", {}))
check("unknown tool returns error JSON", "error" in out, json.dumps(out)[:150])

# 9. Sandbox status via get_status (must include compressor fields + backend)
status = eng.get_status()
check("get_status has compressor fields", "threshold_tokens" in status and "compression_count" in status, str(status)[:150])
check("get_status has backend info", "backend" in status, str(status.get("backend"))[:150])

# 10. clone_for_agent works (deepcopy; engine/sandbox lazily recreated)
try:
    clone = eng.clone_for_agent()
    check("clone_for_agent returns instance", clone is not None and clone.name == "reasoning")
    out = json.loads(clone.handle_tool_call("execute_python", {"code": "print(6*7)"}))
    check("clone executes code", out.get("executed") is True and "42" in out.get("stdout", ""))
except Exception as exc:
    check("clone_for_agent (no crash)", False, str(exc))

print()
if failures:
    print(f"FAILURES ({len(failures)}): {failures}")
    sys.exit(1)
print("ALL PLUGIN LOADER CHECKS PASSED")
