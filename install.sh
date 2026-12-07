#!/bin/bash
# Build step (runs as root with internet, everything under /opt/harness):
#  - Claude Code (pinned) via the bundled Node 22
#  - a Python venv with plephys and its MCP server for the serve container
#  - pure-Python wheels of plephys and the libraries task images lack (pint, fluids, ht),
#    pushed into each task container at the start of a task
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
CLAUDE_CODE_VERSION=2.1.337
export PATH=/opt/harness/node/bin:$PATH
mkdir -p /opt/harness/claude /opt/harness/wheels
npm install --prefix /opt/harness/claude --no-fund --no-audit "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"
uv venv --python 3.12 /opt/harness/venv
uv pip install --python /opt/harness/venv/bin/python "$SRC" websockets
uv pip install --python /opt/harness/venv/bin/python pip
/opt/harness/venv/bin/python -m pip download --no-deps --only-binary :all: -d /opt/harness/wheels \
  pint flexcache flexparser platformdirs typing_extensions fluids ht
uv build --wheel "$SRC" -o /opt/harness/wheels
ls -la /opt/harness/wheels
