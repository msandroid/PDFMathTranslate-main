"""Run pdf2zh_next translation (in-process). Shared by PreciseKernel and v2_worker."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any, Callable


def _apply_env(env: dict[str, str]) -> dict[str, str | None]:
    """Temporarily set env vars; returns previous values for restore."""
    previous: dict[str, str | None] = {}
    for key, value in env.items():
        previous[key] = os.environ.get(key)
        os.environ[key] = value
    return previous


def _restore_env(previous: dict[str, str | None]) -> None:
    for key, old in previous.items():
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def _ensure_next_on_path(next_root: Path | None) -> None:
    if next_root is None:
        return
    root = str(next_root)
    if root not in sys.path:
        sys.path.insert(0, root)


async def run_translation_async(
    cli_args: list[str],
    *,
    next_root: Path | None = None,
    extra_env: dict[str, str] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute pdf2zh_next with v2 ConfigManager (same contract as v2_worker)."""
    _ensure_next_on_path(next_root)
    env_patch = extra_env or {}
    previous = _apply_env(env_patch)
    try:
        sys.argv = ["pdf2zh_next"] + list(cli_args)

        from pdf2zh_next.config.main import ConfigManager
        from pdf2zh_next.high_level import do_translate_async_stream

        settings = ConfigManager().initialize_config()
        input_files = list(settings.basic.input_files)
        settings.basic.input_files = set()

        results: list[dict[str, Any]] = []
        start_time = time.time()

        for file_path in input_files:
            try:
                async for event in do_translate_async_stream(settings, file_path):
                    event_type = event.get("type", "")

                    if event_type in (
                        "progress_start",
                        "progress_update",
                        "progress_end",
                    ):
                        progress_event = {
                            "type": event_type,
                            "stage": event.get("stage", ""),
                            "stage_progress": event.get("stage_progress", 0.0),
                            "stage_current": event.get("stage_current", 0),
                            "stage_total": event.get("stage_total", 0),
                            "overall_progress": event.get("overall_progress", 0.0),
                            "part_index": event.get("part_index", 0),
                            "total_parts": event.get("total_parts", 0),
                        }
                        if progress_callback:
                            progress_callback(progress_event)
                        else:
                            print(json.dumps(progress_event), file=sys.stderr, flush=True)

                    elif event_type == "finish":
                        tr = event.get("translate_result")
                        results.append(
                            {
                                "mono_pdf": (
                                    str(tr.mono_pdf_path)
                                    if tr and tr.mono_pdf_path
                                    else None
                                ),
                                "dual_pdf": (
                                    str(tr.dual_pdf_path)
                                    if tr and tr.dual_pdf_path
                                    else None
                                ),
                                "time_cost": tr.total_seconds if tr else 0.0,
                            }
                        )

                    elif event_type == "error":
                        error_event = {
                            "type": "error",
                            "message": event.get("error", "Unknown error"),
                        }
                        if progress_callback:
                            progress_callback(error_event)
                        else:
                            print(json.dumps(error_event), file=sys.stderr, flush=True)

            except Exception as e:
                error_event = {"type": "error", "message": str(e)}
                if progress_callback:
                    progress_callback(error_event)
                else:
                    print(json.dumps(error_event), file=sys.stderr, flush=True)

        elapsed = time.time() - start_time
        return {"results": results, "time_cost": elapsed}
    finally:
        _restore_env(previous)


def run_translation(
    cli_args: list[str],
    *,
    next_root: Path | None = None,
    extra_env: dict[str, str] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        run_translation_async(
            cli_args,
            next_root=next_root,
            extra_env=extra_env,
            progress_callback=progress_callback,
        )
    )
