"""Bundled pdf2zh font manifest, language maps, and cache helpers (Phase A typography foundation)."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Mirrors for ``_download_font_from_public_mirrors`` (keep in sync with Xcode fetch script).
FONT_PUBLIC_URLS: Dict[str, List[str]] = {
    "GoNotoKurrent-Regular.ttf": [
        "https://github.com/satbyy/go-noto-universal/releases/download/v7.0/GoNotoKurrent-Regular.ttf",
    ],
    "GoNotoKurrent-Bold.ttf": [
        "https://github.com/satbyy/go-noto-universal/releases/download/v7.0/GoNotoKurrent-Bold.ttf",
    ],
    "NotoSerifCJKjp-Regular.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/Japanese/NotoSerifCJKjp-Regular.otf",
    ],
    "NotoSerifCJKsc-Regular.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf",
    ],
    "NotoSerifCJKtc-Regular.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/TraditionalChinese/NotoSerifCJKtc-Regular.otf",
    ],
    "NotoSerifCJKkr-Regular.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/Korean/NotoSerifCJKkr-Regular.otf",
    ],
    "NotoSerifCJKjp-Bold.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/Japanese/NotoSerifCJKjp-Bold.otf",
    ],
    "NotoSerifCJKsc-Bold.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Bold.otf",
    ],
    "NotoSerifCJKtc-Bold.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/TraditionalChinese/NotoSerifCJKtc-Bold.otf",
    ],
    "NotoSerifCJKkr-Bold.otf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/Korean/NotoSerifCJKkr-Bold.otf",
    ],
}

LEGACY_BUNDLE_FONT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "NotoSerifCJKjp-Regular.otf": ("SourceHanSerifJP-Regular.ttf",),
    "NotoSerifCJKsc-Regular.otf": ("SourceHanSerifCN-Regular.ttf",),
    "NotoSerifCJKtc-Regular.otf": ("SourceHanSerifTW-Regular.ttf",),
    "NotoSerifCJKkr-Regular.otf": ("SourceHanSerifKR-Regular.ttf",),
}

# Shipped in TranslateBlue.app/PDF2ZHFonts (see TranslateBlue/PDF2ZHFonts/manifest.json).
BUNDLE_CORE_FONT_NAMES: Tuple[str, ...] = (
    "GoNotoKurrent-Regular.ttf",
    "GoNotoKurrent-Bold.ttf",
    "NotoSerifCJKjp-Regular.otf",
    "NotoSerifCJKsc-Regular.otf",
    "NotoSerifCJKtc-Regular.otf",
    "NotoSerifCJKkr-Regular.otf",
)

BUNDLE_OPTIONAL_FONT_NAMES: Tuple[str, ...] = (
    "NotoSerifCJKjp-Bold.otf",
    "NotoSerifCJKsc-Bold.otf",
    "NotoSerifCJKtc-Bold.otf",
    "NotoSerifCJKkr-Bold.otf",
)

MIN_FONT_BYTES = 4096

NOTO_SCRIPT_LANGS: Tuple[str, ...] = (
    "am",
    "ar",
    "bn",
    "brx",
    "bg",
    "chr",
    "el",
    "gu",
    "iw",
    "hi",
    "kn",
    "ml",
    "mr",
    "ru",
    "sr",
    "ta",
    "te",
    "th",
    "ur",
    "uk",
)

CJK_TARGET_LANGS: Dict[str, Tuple[str, ...]] = {
    "sc": ("zh-cn", "zh-hans", "zh"),
    "tc": ("zh-tw", "zh-hant"),
    "jp": ("ja",),
    "kr": ("ko",),
}


def build_lang_font_map(*, bold: bool) -> Dict[str, str]:
    """Map BCP-like pdf2zh lang codes to bundled/cache font basenames."""
    face = "Bold" if bold else "Regular"
    gonoto = f"GoNotoKurrent-{face}.ttf"
    out: Dict[str, str] = {la: gonoto for la in NOTO_SCRIPT_LANGS}
    for suffix, langs in CJK_TARGET_LANGS.items():
        for la in langs:
            out[la] = f"NotoSerifCJK{suffix}-{face}.otf"
    return out


LANG_REGULAR_FONT_MAP = build_lang_font_map(bold=False)
LANG_BOLD_FONT_MAP = build_lang_font_map(bold=True)


def font_name_for_lang(lang: str, *, bold: bool = False) -> str:
    lang = lang.lower()
    table = LANG_BOLD_FONT_MAP if bold else LANG_REGULAR_FONT_MAP
    return table.get(lang, "GoNotoKurrent-Bold.ttf" if bold else "GoNotoKurrent-Regular.ttf")


def pdf2zh_font_cache_dir() -> Path:
    base = os.environ.get("PDF2ZH_FONT_CACHE_DIR", "").strip()
    if base:
        p = Path(base)
        p.mkdir(parents=True, exist_ok=True)
        return p
    d = Path.home() / "Library" / "Caches" / "TranslateBlue" / "pdf2zh_fonts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bundle_fonts_dir() -> Optional[Path]:
    raw = os.environ.get("PDF2ZH_BUNDLE_FONTS_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def _font_file_ok(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > MIN_FONT_BYTES
    except OSError:
        return False


def resolve_font_in_bundle_dir(bundle_dir: Path, font_name: str) -> Optional[Path]:
    names = (font_name,) + LEGACY_BUNDLE_FONT_ALIASES.get(font_name, ())
    for name in names:
        cand = bundle_dir / name
        if _font_file_ok(cand):
            return cand
    return None


def validate_bundle_font_directory(
    bundle_dir: Optional[Path] = None,
    *,
    require_optional: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    Return (present_core, missing_core) font basenames under ``bundle_dir``.
    Logs warnings for missing optional bold CJK when not required.
    """
    root = bundle_dir or bundle_fonts_dir()
    if root is None:
        return [], list(BUNDLE_CORE_FONT_NAMES)

    present: List[str] = []
    missing: List[str] = []
    for name in BUNDLE_CORE_FONT_NAMES:
        if resolve_font_in_bundle_dir(root, name):
            present.append(name)
        else:
            missing.append(name)

    if missing:
        logger.warning(
            "pdf2zh bundle fonts incomplete: missing core %s (dir=%s)",
            missing,
            root,
        )
    else:
        logger.info(
            "pdf2zh bundle fonts OK: %d core file(s) in %s",
            len(present),
            root,
        )

    optional_missing: List[str] = []
    for name in BUNDLE_OPTIONAL_FONT_NAMES:
        if resolve_font_in_bundle_dir(root, name):
            continue
        optional_missing.append(name)

    if optional_missing:
        level = logging.WARNING if require_optional else logging.INFO
        logger.log(
            level,
            "pdf2zh bundle optional fonts absent: %s (bold CJK falls back to GoNoto)",
            optional_missing,
        )

    return present, missing


def warm_font_cache_from_bundle(
    bundle_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> int:
    """
    Copy bundled fonts into ``PDF2ZH_FONT_CACHE_DIR`` when cache entry is missing or tiny.
    Returns number of files copied/updated.
    """
    root = bundle_dir or bundle_fonts_dir()
    if root is None:
        return 0
    dest_root = cache_dir or pdf2zh_font_cache_dir()
    copied = 0
    for name in (*BUNDLE_CORE_FONT_NAMES, *BUNDLE_OPTIONAL_FONT_NAMES):
        src = resolve_font_in_bundle_dir(root, name)
        if src is None:
            continue
        dest = dest_root / name
        if _font_file_ok(dest) and dest.stat().st_size >= src.stat().st_size:
            continue
        try:
            shutil.copy2(src, dest)
            copied += 1
            logger.info("pdf2zh font cache warm: %s -> %s", src, dest)
        except OSError as e:
            logger.warning("pdf2zh font cache warm failed %s: %s", name, e)
    return copied


def all_manifest_font_names(*, include_optional: bool = True) -> Iterable[str]:
    yield from BUNDLE_CORE_FONT_NAMES
    if include_optional:
        yield from BUNDLE_OPTIONAL_FONT_NAMES
