#!/usr/bin/env python3
"""Subprocess worker — runs pdf2zh_next translation in an isolated venv.

Protocol:
  - stdin:  JSON array of CLI args (e.g. ["file.pdf", "--lang-out", "zh", "--openai"])
  - stdout: JSON result (last line, after all progress events)
  - stderr: JSON-lines progress events and log output

This script is executed by PreciseKernel using the venv's Python interpreter.
v2's ConfigManager handles all config parsing from sys.argv + PDF2ZH_* env vars.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time


def _redirect_stdout_to_stderr():
    """Redirect stdout to stderr so library log output doesn't pollute JSON results.

    We save the real stdout fd for writing the final JSON result.
    """
    real_stdout_fd = os.dup(1)  # save fd 1
    os.dup2(2, 1)  # point fd 1 → stderr
    return os.fdopen(real_stdout_fd, "w")


# Redirect before any pdf2zh_next imports (they configure logging on import)
_real_stdout = _redirect_stdout_to_stderr()


async def run_translation(cli_args: list[str]) -> dict:
    """Execute translation using v2's own config parsing."""
    from pdf2zh.kernel.platform import resolve_next_root
    from pdf2zh.kernel.v2_runner import run_translation_async

    return await run_translation_async(cli_args, next_root=resolve_next_root())


def main():
    raw = sys.stdin.read()
    try:
        cli_args = json.loads(raw)
    except json.JSONDecodeError as e:
        error = {"type": "error", "message": f"Invalid JSON input: {e}"}
        print(json.dumps(error), file=sys.stderr, flush=True)
        sys.exit(1)

    if not isinstance(cli_args, list):
        error = {"type": "error", "message": "Expected JSON array of CLI args"}
        print(json.dumps(error), file=sys.stderr, flush=True)
        sys.exit(1)

    result = asyncio.run(run_translation(cli_args))
    _real_stdout.write(json.dumps(result) + "\n")
    _real_stdout.flush()


if __name__ == "__main__":
    main()
