"""Platform helpers for pdf2zh kernel (desktop venv vs iOS embedded Python)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_ios_embedded() -> bool:
    """True when running inside the TranslateBlue embedded Python runtime."""
    if sys.platform == "ios":
        return True
    return os.environ.get("PDF2ZH_EMBEDDED", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def kernel_dir() -> Path:
    return Path(__file__).resolve().parent


def default_next_bundle_dir() -> Path:
    """Vendor submodule path (desktop git submodule)."""
    return kernel_dir() / "PDFMathTranslate-next.git"


def resolve_next_root() -> Path | None:
    """Directory containing pdf2zh_next (pyproject.toml or importable package)."""
    override = os.environ.get("PDF2ZH_NEXT_ROOT", "").strip()
    if override:
        root = Path(override).expanduser().resolve()
        if root.is_dir():
            return root

    for candidate in (
        default_next_bundle_dir(),
        kernel_dir().parent / "PDFMathTranslate-next",
        kernel_dir().parent.parent / "PDFMathTranslate-next",
    ):
        if candidate.is_dir() and (candidate / "pyproject.toml").exists():
            return candidate.resolve()

    try:
        import pdf2zh_next  # noqa: F401
    except ImportError:
        return None

    mod_dir = Path(getattr(pdf2zh_next, "__file__", "")).resolve().parent
    if mod_dir.is_dir():
        return mod_dir.parent if mod_dir.name == "pdf2zh_next" else mod_dir
    return None


def pdf2zh_next_importable() -> bool:
    try:
        import pdf2zh_next  # noqa: F401
    except ImportError:
        return False
    return True


def precise_inprocess_usable() -> bool:
    """True when pdf2zh_next Precise can run in-process (required on iOS; no subprocess)."""
    if not pdf2zh_next_importable():
        return False
    try:
        import pydantic_core._pydantic_core  # noqa: F401
    except Exception:
        return False
    try:
        from pdf2zh_next.config.main import ConfigManager  # noqa: F401
    except Exception:
        return False
    return True


def embedded_python_executable() -> str:
    return sys.executable
