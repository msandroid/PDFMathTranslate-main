#!/usr/bin/env python3
"""Verify translate_patch passes noto_bold_name/noto_bold before envs (no pdf2zh imports)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TARGETS = [
    REPO / "PDFMathTranslate-main" / "pdf2zh" / "high_level.py",
    REPO / "PDFMathTranslate-ios" / "pdf2zh" / "high_level.py",
]
EXPECTED_ARGS = [
    "noto_bold_name",
    "noto_bold",
    "envs",
    "prompt",
    "ignore_cache",
]


def _find_translate_converter_call(tree: ast.AST) -> ast.Call | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "TranslateConverter":
            return node
    return None


def verify(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    call = _find_translate_converter_call(tree)
    if call is None:
        raise AssertionError(f"{path}: TranslateConverter(...) not found")
    args = [ast.unparse(a) for a in call.args]
    if args[10:15] != EXPECTED_ARGS:
        raise AssertionError(f"{path}: args[10:15]={args[10:15]!r}, expected {EXPECTED_ARGS!r}")
    for kw in call.keywords:
        if kw.arg in ("noto_bold_name", "noto_bold"):
            raise AssertionError(f"{path}: duplicate keyword {kw.arg!r}")


def main() -> int:
    for path in TARGETS:
        if not path.is_file():
            print(f"SKIP missing {path}", file=sys.stderr)
            continue
        verify(path)
        print(f"OK {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
