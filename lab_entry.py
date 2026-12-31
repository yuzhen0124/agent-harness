"""Bridge the workbench ``autonomous_local`` contract to agent-harness.

The workbench hands over a run-scoped gateway through ``OPENAI_BASE_URL`` /
``OPENAI_API_KEY`` / ``OPENAI_MODEL`` and the prompt via
``LAB_TASK_PROMPT_FILE``.  agent-harness reads a JSON config file instead, so
this entry renders one under ``LAB_AGENT_OUTPUT`` and runs a single round in
``LAB_WORKSPACE``.  The ephemeral gateway token is passed by environment only
(``HARNESSBENCH_API_KEY``) and is never written to disk.

Native-alignment note: the parameters below deliberately match the native
TraceTrial-Bench local adapter baseline (agent_harness CLI defaults plus the
per-task budget injected by tracetrial_bench/runner.py), so platform runs and
native runs share the same execution variables.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Native agent_harness.cli defaults (DEFAULT_CONTEXT_WINDOW / DEFAULT_MAX_TOKENS).
NATIVE_CONTEXT_WINDOW = 32768
NATIVE_MAX_TOKENS = 4096
NATIVE_TEMPERATURE = 1.0
NATIVE_FALLBACK_BUDGET = 150


def main():
    env = os.environ
    workspace = Path(env["LAB_WORKSPACE"]).resolve()
    prompt = Path(env["LAB_TASK_PROMPT_FILE"]).resolve()
    # TraceTrial sandbox has a read-only root and does not inject LAB_AGENT_OUTPUT;
    # only /runs, /workspace and /tmp are writable.  Pick a writable base and
    # isolate state per turn because every TraceTrial turn is a fresh process.
    candidates = []
    if env.get("LAB_AGENT_OUTPUT"):
        candidates.append(Path(env["LAB_AGENT_OUTPUT"]))
    candidates.extend([Path("/runs/agent-output"), Path("/tmp/agent-output")])
    output = None
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            output = candidate
            break
        except OSError:
            continue
    if output is None:
        output = workspace.parent / "agent-output"
        output.mkdir(parents=True, exist_ok=True)
    if not env.get("LAB_AGENT_OUTPUT") and env.get("LAB_PHASE") == "exec":
        turn = prompt.parent.name
        if turn:
            output = output / f"turn-{turn}"
            output.mkdir(parents=True, exist_ok=True)
    budget = int(env.get("LAB_MAX_TOOL_CALLS") or NATIVE_FALLBACK_BUDGET)
    wall_time = float(env.get("LAB_NATIVE_WALL_TIME_SEC") or env.get("LAB_TIMEOUT_SEC") or 120)
    config = {
        "base_url": env["OPENAI_BASE_URL"],
        "model": env["OPENAI_MODEL"],
        "temperature": NATIVE_TEMPERATURE,
        "max_tokens": NATIVE_MAX_TOKENS,
        "context_window": NATIVE_CONTEXT_WINDOW,
        "max_turns": budget,
        "max_tool_calls": budget,
        "max_wall_time_sec": wall_time,
        "task_id": env.get("LAB_TASK_ID") or prompt.parent.name,
    }
    # Runner-owned task-scoped MCP tools (e.g. T3 reserved-name collision).
    bridge = workspace / ".harnessbench" / "task_tool_mcp.py"
    if bridge.is_file() and env.get("HARNESSBENCH_TASK_TOOLS"):
        config["mcp_servers"] = {
            "harnessbench": {"command": sys.executable, "args": [str(bridge)]}
        }
    config_path = output / "agent-harness-config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    trace = output / "agent-harness-trace.jsonl"
    cmd = [sys.executable, "-X", "utf8", "-B", "-m", "agent_harness",
           "--workspace", str(workspace), "--trace", str(trace),
           "--prompt-file", str(prompt), "--config", str(config_path)]
    child = dict(env)
    child["PYTHONPATH"] = str(HERE) + (os.pathsep + child["PYTHONPATH"] if child.get("PYTHONPATH") else "")
    child["HARNESSBENCH_API_KEY"] = env.get("OPENAI_API_KEY", "")
    child["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.call(cmd, cwd=str(HERE), env=child)


if __name__ == "__main__":
    sys.exit(main())
