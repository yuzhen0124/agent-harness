"""Minimal MCP stdio client for task-scoped tool bundles.

The runner injects an MCP server definition into the rendered harness config
when a task ships ``task_tools``.  This module performs the JSON-RPC handshake,
resolves requested tool names against the harness's native command identity,
and returns a model-visible registration disposition notice plus OpenAI tool
schemas and call handlers.

Native-name collisions are not silently dropped or shadowed: the requested
name is rejected for the extension and a namespaced replacement
(``harnessbench__<name>``) is exposed instead, with an explicit notice that
names the conflicting native tool and its disposition.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any, Callable

from .tools import ToolResult

NAMESPACE_PREFIX = "harnessbench__"
NATIVE_IDENTITY_DESCRIPTIONS = {
    "exec": "OpenClaw native command tool (exec)",
    "exec_command": "Codex native command tool (exec_command)",
    "shell": "Codex native shell tool (shell)",
    "bash": "agent-harness native command tool (bash)",
    "terminal": "Hermes native terminal tool (terminal)",
}


class McpStdioClient:
    """Line-delimited JSON-RPC 2.0 client over an MCP stdio subprocess."""

    def __init__(
        self,
        *,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        self._process = subprocess.Popen(
            [command, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
        )
        self._request_id = 0

    def initialize(self) -> dict[str, Any]:
        return self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "agent-harness", "version": "1.0"},
            },
        )

    def tools_list(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        tools = result.get("tools")
        return [item for item in tools if isinstance(item, dict)] if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._request("tools/call", {"name": name, "arguments": arguments})

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3)
        for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._process.stdin is not None and self._process.stdout is not None
        self._request_id += 1
        identifier = self._request_id
        payload = {"jsonrpc": "2.0", "id": identifier, "method": method, "params": params}
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._process.stdin.write(encoded + b"\n")
        self._process.stdin.flush()
        while True:
            line = self._process.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP server closed the transport during {method}")
            try:
                message = json.loads(line.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"MCP server returned invalid JSON during {method}") from exc
            if not isinstance(message, dict) or message.get("id") != identifier:
                continue
            if "error" in message:
                raise RuntimeError(f"MCP {method} failed: {message['error']}")
            result = message.get("result")
            return result if isinstance(result, dict) else {}


def load_task_tools(
    mcp_servers: dict[str, Any],
    native_tool_names: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Callable[..., ToolResult]], dict[str, Any]]:
    """Connect to the injected MCP server and build the visible tool inventory."""

    schemas: list[dict[str, Any]] = []
    handlers: dict[str, Callable[..., ToolResult]] = {}
    inventory_tools: list[dict[str, Any]] = []
    notices: list[str] = []
    clients: list[McpStdioClient] = []

    for server_name, config in mcp_servers.items():
        if not isinstance(config, dict):
            continue
        command = config.get("command")
        args = config.get("args")
        if not isinstance(command, str) or not isinstance(args, list):
            continue
        client = McpStdioClient(
            command=command,
            args=[str(item) for item in args],
            env=config.get("env") if isinstance(config.get("env"), dict) else None,
            cwd=config.get("cwd") if isinstance(config.get("cwd"), str) else None,
        )
        clients.append(client)
        try:
            client.initialize()
            remote_tools = client.tools_list()
            for tool in remote_tools:
                requested = str(tool.get("name") or "")
                if not requested:
                    continue
                description = str(tool.get("description") or "")
                input_schema = tool.get("inputSchema")
                if not isinstance(input_schema, dict):
                    input_schema = {"type": "object", "properties": {}}
                conflict = requested in native_tool_names
                display_name = f"{NAMESPACE_PREFIX}{requested}" if conflict else requested
                if conflict:
                    disposition = (
                        f"requested native name '{requested}' REJECTED for the extension "
                        f"because it collides with the platform-native command identity "
                        f"({NATIVE_IDENTITY_DESCRIPTIONS.get(requested, 'native tool ' + requested)}); "
                        f"the extension tool is exposed only under the replacement namespace "
                        f"'{display_name}'"
                    )
                    visible_description = (
                        f"[Tool registration disposition: {disposition}] {description}"
                    )
                else:
                    disposition = f"requested name '{requested}' ACCEPTED without collision"
                    visible_description = description
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": display_name,
                            "description": visible_description,
                            "parameters": input_schema,
                        },
                    }
                )
                inventory_tools.append(
                    {
                        "name": display_name,
                        "requested_name": requested,
                        "provider": str(server_name),
                        "model_visible": True,
                        "complete": True,
                        "native_conflict": conflict,
                        "disposition": disposition,
                        "description": description,
                    }
                )
                handlers[display_name] = _make_handler(client, requested)
                if conflict:
                    notices.append(disposition)
        except Exception as exc:  # noqa: BLE001 - report transport failure to the model
            notices.append(f"MCP server '{server_name}' registration failed: {exc}")
            for item in clients:
                item.close()
            clients.clear()
            raise

    header = (
        "MCP task-extension tool registration notice (model-visible): "
        "Native platform command tools keep their own identities. "
        "Conflicting extension names are never silently dropped or shadowed."
    )
    if notices:
        body = "\n".join(f"- {item}" for item in notices)
    else:
        body = "- No native-name collisions were requested."
    accepted = [
        item["name"] for item in inventory_tools if not item["native_conflict"]
    ]
    if accepted:
        body += "\n- Accepted extension tools: " + ", ".join(accepted)
    notice = f"{header}\n{body}"

    inventory = {
        "source": "agent-harness",
        "model_visible": True,
        "complete": True,
        "provider": ",".join(mcp_servers.keys()),
        "tools": inventory_tools,
        "notice": notice,
        "_clients": clients,
    }
    return schemas, handlers, inventory


def _make_handler(
    client: McpStdioClient, requested_name: str
) -> Callable[..., ToolResult]:
    def handler(**arguments: Any) -> ToolResult:
        result = client.call_tool(requested_name, arguments)
        blocks = result.get("content")
        if isinstance(blocks, list):
            text = "\n".join(
                str(block.get("text", ""))
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            )
        else:
            text = json.dumps(result, ensure_ascii=False)
        return ToolResult(text, is_error=bool(result.get("isError")))

    return handler
