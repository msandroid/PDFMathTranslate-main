"""Stable entry for iOS/macOS host — kernel routing without duplicating CLI logic."""

from __future__ import annotations

import logging
from pathlib import Path
from string import Template
from typing import Any, Callable, Dict, List, Optional

from pdf2zh.kernel import KernelRegistry
from pdf2zh.kernel.protocol import TranslateRequest, TranslateResult

logger = logging.getLogger(__name__)


def available_modes() -> list[str]:
    return KernelRegistry.available()


def precise_is_available() -> bool:
    try:
        from pdf2zh.kernel.platform import is_ios_embedded, precise_inprocess_usable

        if is_ios_embedded():
            return precise_inprocess_usable()
        return KernelRegistry.get("precise").is_available()
    except KeyError:
        return False
    except ImportError:
        return False


def _progress_adapter(handler: Any) -> Callable[[dict], None] | None:
    if handler is None:
        return None

    def _cb(event: dict) -> None:
        try:
            handler(event)
        except TypeError:
            handler(
                event.get("overall_progress", 0.0),
                event.get("type", ""),
            )

    return _cb


def translate_with_kernel(
    *,
    mode: str = "fast",
    files: list[str],
    output: str = "",
    pages: Optional[list[int] | str] = None,
    lang_in: str = "",
    lang_out: str = "",
    service: str = "",
    thread: int = 4,
    vfont: str = "",
    vchar: str = "",
    envs: Optional[Dict[str, str]] = None,
    prompt: Optional[str] = None,
    skip_subset_fonts: bool = False,
    ignore_cache: bool = False,
    compatible: bool = False,
    debug: bool = False,
    progress_handler: Any = None,
) -> list[tuple[str, str]]:
    """Run translation via kernel registry. Returns list of (mono_path, dual_path)."""
    KernelRegistry.switch(mode)
    kernel = KernelRegistry.get()

    prompt_text = None
    if prompt:
        prompt_text = prompt.template if isinstance(prompt, Template) else str(prompt)

    request = TranslateRequest(
        files=list(files),
        output=output or "",
        pages=pages,
        lang_in=lang_in,
        lang_out=lang_out,
        service=service,
        thread=thread,
        vfont=vfont,
        vchar=vchar,
        envs=dict(envs or {}),
        prompt=prompt_text,
        skip_subset_fonts=skip_subset_fonts,
        ignore_cache=ignore_cache,
        compatible=compatible,
        debug=debug,
    )

    logger.info("kernel_bridge: mode=%s kernel=%s files=%s", mode, kernel.name, files)
    results = kernel.translate(request, callback=_progress_adapter(progress_handler))

    out: list[tuple[str, str]] = []
    for item in results:
        mono = str(item.mono_pdf) if item.mono_pdf else ""
        dual = str(item.dual_pdf) if item.dual_pdf else ""
        out.append((mono, dual))
    return out


def read_result_bytes(
    mono_path: str,
    dual_path: str,
    *,
    prefer_dual: bool = True,
) -> tuple[bytes | None, bytes | None]:
    """Load output PDF bytes from kernel result paths."""
    mono_bytes = None
    dual_bytes = None
    if mono_path and Path(mono_path).is_file():
        mono_bytes = Path(mono_path).read_bytes()
    if dual_path and Path(dual_path).is_file():
        dual_bytes = Path(dual_path).read_bytes()
    if prefer_dual and dual_bytes is None and mono_bytes is not None:
        dual_bytes = mono_bytes
    return mono_bytes, dual_bytes
