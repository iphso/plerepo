"""MCP server exposing plephys to any agent: `python -m plephys.server` (stdio) or
`python -m plephys.server --http 8765` (streamable HTTP, for running as a shared service).

Four tools keep the agent's context small no matter how many functions plephys grows:
find_tools -> describe_tool -> call_tool, plus list_objects for stored handles.
"""

from __future__ import annotations

import json
import sys

from mcp.server.mcpserver import MCPServer

from . import api

INSTRUCTIONS = """Deterministic, unit-checked engineering calculations (electrical, mechanical,
structural, civil, geotechnical, cost/LCC, document currency). Never do engineering arithmetic in
your head: find_tools -> describe_tool (read the docstring: equation, reference, validity) ->
call_tool. Pass quantities as strings with units ("480 V", "1500 kVA", "95 degF") or
{"value":..,"unit":..}. Code tables (NEC, ASCE 7 coefficients...) are inputs: read them from the
project's own documents. Use keep=true to hold stateful objects (estimates, data tables) and call
their methods as "$handle.method"."""

mcp = MCPServer("plephys", instructions=INSTRUCTIONS)


@mcp.tool()
def find_tools(query: str, limit: int = 20) -> str:
    """Search the engineering tool catalogue by keywords (e.g. 'short circuit transformer',
    'bearing capacity footing', 'NIST UPV energy'). Returns names + one-line summaries."""
    return json.dumps(api.search(query, limit))


@mcp.tool()
def describe_tool(name: str) -> str:
    """Full signature, parameters and docstring (equation, reference, units, validity) of a tool."""
    try:
        d = api.describe(name)
    except KeyError as e:
        return json.dumps({"error": str(e)})
    if len(d.get("module_doc", "")) > 4000:
        d["module_doc"] = d["module_doc"][:4000] + " ..."
    return json.dumps(d)


@mcp.tool()
def call_tool(name: str, args_json: str = "{}", keep: str = "") -> str:
    """Call a tool. args_json: JSON object of keyword args (or a JSON list of positional args).
    keep: optional handle name (e.g. "$est") to store the returned object for later method calls
    such as name="$est.subtotal"."""
    try:
        args = json.loads(args_json) if args_json else {}
    except json.JSONDecodeError as e:
        return json.dumps({"ok": False, "error": f"args_json is not valid JSON: {e}"})
    return json.dumps(api.call(name, args, keep=keep or False), default=str)


@mcp.tool()
def list_objects() -> str:
    """Stored object handles (from keep=...) and their types."""
    return json.dumps(api.objects())


@mcp.tool()
def catalogue() -> str:
    """Every tool name grouped by module."""
    return json.dumps(api.catalogue())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--http"]:
        port = int(argv[1]) if len(argv) > 1 else 8765
        mcp.run("streamable-http", port=port)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
