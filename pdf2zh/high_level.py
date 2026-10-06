"""Functions that can be used for the most common use-cases for pdf2zh.six"""

import asyncio
import io
import json
import os
import re
import sys
import tempfile
import logging
from asyncio import CancelledError
from pathlib import Path
from string import Template
from typing import Any, BinaryIO, List, Optional, Dict

import numpy as np
import requests
import tqdm
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfexceptions import PDFValueError
from pdfminer.pdfinterp import PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
try:
    import fitz
    Document = fitz.Document
    Font = fitz.Font
except Exception:
    Document = None  # type: ignore[misc, assignment]
    Font = None  # type: ignore[misc, assignment]

from pdf2zh.converter import TranslateConverter
from pdf2zh.font_bundle import (
    FONT_PUBLIC_URLS as _FONT_PUBLIC_URLS,
    LEGACY_BUNDLE_FONT_ALIASES as _LEGACY_BUNDLE_FONT_ALIASES,
    NOTO_SCRIPT_LANGS as noto_list,
    font_name_for_lang,
    pdf2zh_font_cache_dir as _pdf2zh_font_cache_dir,
    resolve_font_in_bundle_dir,
    validate_bundle_font_directory,
    warm_font_cache_from_bundle,
)
from pdf2zh.doclayout import OnnxModel
from pdf2zh.layout_json import load_layout_box_from_json_file
from pdf2zh.pdfinterp import PDFPageInterpreterEx

from pdf2zh.config import ConfigManager
from babeldoc.assets.assets import get_font_and_metadata

NOTO_NAME = "noto"
NOTO_BOLD_NAME = "noto-bold"

logger = logging.getLogger(__name__)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


# Byaidu PDFMathTranslate translate_patch reserved layout classes (unchanged from upstream).
_BYAIDU_TRANSLATE_PATCH_VCLS = (
    "abandon",
    "figure",
    "table",
    "isolate_formula",
    "formula_caption",
)


def fork_layout_mask_extras_enabled() -> bool:
    """Fork-only dilate/caption overlay. Off by default — product iOS uses upstream mask as-is."""
    return _env_flag("PDF2ZH_FORK_LAYOUT_MASK")


def apply_translate_patch_layout_mask(box, page_layout, h: int, w: int) -> None:
    """Paint 2D layout mask from YOLO — same logic as Byaidu/PDFMathTranslate high_level.translate_patch."""
    vcls = list(_BYAIDU_TRANSLATE_PATCH_VCLS)
    for i, d in enumerate(page_layout.boxes):
        if page_layout.names[int(d.cls)] not in vcls:
            x0, y0, x1, y1 = d.xyxy.squeeze()
            x0, y0, x1, y1 = (
                np.clip(int(x0 - 1), 0, w - 1),
                np.clip(int(h - y1 - 1), 0, h - 1),
                np.clip(int(x1 + 1), 0, w - 1),
                np.clip(int(h - y0 + 1), 0, h - 1),
            )
            box[y0:y1, x0:x1] = i + 2
    for i, d in enumerate(page_layout.boxes):
        if page_layout.names[int(d.cls)] in vcls:
            x0, y0, x1, y1 = d.xyxy.squeeze()
            x0, y0, x1, y1 = (
                np.clip(int(x0 - 1), 0, w - 1),
                np.clip(int(h - y1 - 1), 0, h - 1),
                np.clip(int(x1 + 1), 0, w - 1),
                np.clip(int(h - y0 + 1), 0, h - 1),
            )
            box[y0:y1, x0:x1] = 0


def figure_mask_dilate_px() -> int:
    """Pixels to expand reserved figure mask (cls==0) after YOLO paint."""
    raw = os.environ.get("PDF2ZH_FIGURE_MASK_DILATE_PX", "20").strip()
    try:
        return max(0, min(48, int(raw)))
    except ValueError:
        return 12


def _xyxy_to_mask_rect(xyxy, h: int, w: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = xyxy.squeeze()
    return (
        int(np.clip(int(x0 - 1), 0, w - 1)),
        int(np.clip(int(h - y1 - 1), 0, h - 1)),
        int(np.clip(int(x1 + 1), 0, w - 1)),
        int(np.clip(int(h - y0 + 1), 0, h - 1)),
    )


def dilate_figure_reserved_mask(box: np.ndarray, dilate_px: int) -> np.ndarray:
    """Morphologically expand cls==0 regions so reflow clip covers raster bleed."""
    if dilate_px <= 0:
        return box
    reserved = box == 0
    if not np.any(reserved):
        return box
    acc = reserved.copy()
    h, w = acc.shape
    for r in range(1, dilate_px + 1):
        if r < h:
            acc[r:, :] |= reserved[: h - r, :]
            acc[: h - r, :] |= reserved[r:, :]
        if r < w:
            acc[:, r:] |= reserved[:, : w - r]
            acc[:, : w - r] |= reserved[:, r:]
    out = box.copy()
    out[acc] = 0
    return out


def reserve_caption_boxes_overlapping_figures(
    box: np.ndarray,
    page_layout,
    *,
    overlap_ratio: float = 0.4,
) -> np.ndarray:
    """Paint figure_caption regions as reserved when they sit on figure art."""
    names = page_layout.names
    h, w = box.shape
    for d in page_layout.boxes:
        if names[int(d.cls)] != "figure_caption":
            continue
        x0i, y0i, x1i, y1i = _xyxy_to_mask_rect(d.xyxy, h, w)
        if y1i <= y0i or x1i <= x0i:
            continue
        region = box[y0i:y1i, x0i:x1i]
        if region.size == 0:
            continue
        if float(np.mean(region == 0)) >= overlap_ratio:
            box[y0i:y1i, x0i:x1i] = 0
    return box


def _subset_fonts_safe(doc: Document, *, skip: bool, label: str) -> bool:
    """Upstream subset_fonts(fallback=True); tolerate iOS PyMuPDF without fallback kw."""
    if skip or doc is None:
        return False
    subset = getattr(doc, "subset_fonts", None)
    if not callable(subset):
        logger.warning("subset_fonts missing label=%s", label)
        return False
    try:
        import inspect

        params = inspect.signature(subset).parameters
        supports_fallback = "fallback" in params
    except Exception:
        supports_fallback = False
    attempts: list[dict[str, object]] = (
        [{"fallback": True}, {"fallback": False}] if supports_fallback else [{}]
    )
    for kwargs in attempts:
        try:
            subset(**kwargs)
            logger.debug(
                "subset_fonts ok label=%s kwargs=%s",
                label,
                kwargs or "none",
            )
            return True
        except TypeError:
            try:
                subset()
                logger.debug("subset_fonts ok label=%s (no kwargs)", label)
                return True
            except Exception as e:
                logger.warning("subset_fonts failed label=%s: %s", label, e)
        except Exception as e:
            logger.warning(
                "subset_fonts failed label=%s kwargs=%s: %s",
                label,
                kwargs or "none",
                e,
            )
    return False


# Legacy SourceHan*.ttf mirror keys (older bundles / cache filenames).
_FONT_PUBLIC_URLS = {
    **_FONT_PUBLIC_URLS,
    "SourceHanSerifJP-Regular.ttf": _FONT_PUBLIC_URLS["NotoSerifCJKjp-Regular.otf"],
    "SourceHanSerifCN-Regular.ttf": _FONT_PUBLIC_URLS["NotoSerifCJKsc-Regular.otf"],
    "SourceHanSerifTW-Regular.ttf": _FONT_PUBLIC_URLS["NotoSerifCJKtc-Regular.otf"],
    "SourceHanSerifKR-Regular.ttf": _FONT_PUBLIC_URLS["NotoSerifCJKkr-Regular.otf"],
}


def _try_font_from_bundle_dir(font_name: str) -> Optional[str]:
    bundle_dir = os.environ.get("PDF2ZH_BUNDLE_FONTS_DIR", "").strip()
    if not bundle_dir:
        return None
    resolved = resolve_font_in_bundle_dir(Path(bundle_dir), font_name)
    if resolved is None:
        return None
    logger.info("Using bundled pdf2zh font: %s", resolved)
    return resolved.as_posix()


def _download_font_from_public_mirrors(font_name: str) -> Optional[str]:
    urls = _FONT_PUBLIC_URLS.get(font_name, [])
    if not urls:
        return None
    dest = _pdf2zh_font_cache_dir() / font_name
    if dest.is_file() and dest.stat().st_size > 4096:
        logger.info("Using cached pdf2zh font: %s", dest)
        return dest.as_posix()
    for url in urls:
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            logger.info("Downloaded pdf2zh font from mirror: %s -> %s", url, dest)
            return dest.as_posix()
        except Exception as e:
            logger.warning("Font mirror failed %s: %s", url, e)
    return None

def check_files(files: List[str]) -> List[str]:
    files = [
        f for f in files if not f.startswith("http://")
    ]  # exclude online files, http
    files = [
        f for f in files if not f.startswith("https://")
    ]  # exclude online files, https
    missing_files = [file for file in files if not os.path.exists(file)]
    return missing_files


def translate_patch(
    inf: BinaryIO,
    pages: Optional[list[int]] = None,
    vfont: str = "",
    vchar: str = "",
    thread: int = 0,
    doc_zh: Document = None,
    lang_in: str = "",
    lang_out: str = "",
    service: str = "",
    noto_name: str = "",
    noto: Font = None,
    noto_bold_name: str = "",
    noto_bold: Font = None,
    callback: object = None,
    cancellation_event: asyncio.Event = None,
    model: OnnxModel = None,
    envs: Dict = None,
    prompt: Template = None,
    ignore_cache: bool = False,
    layout_json_paths: Optional[Dict[int, str]] = None,
    **kwarg: Any,
) -> None:
    rsrcmgr = PDFResourceManager()
    layout = {}
    device = TranslateConverter(
        rsrcmgr,
        vfont,
        vchar,
        thread,
        layout,
        lang_in,
        lang_out,
        service,
        noto_name,
        noto,
        envs,
        prompt,
        ignore_cache,
    )

    assert device is not None
    # TB-0281: on-device bridge failure counts are per job (the app reuses one interpreter for every PDF).
    reset_bridge_stats = getattr(device.translator, "reset_bridge_stats", None)
    if reset_bridge_stats is not None:
        reset_bridge_stats()
    obj_patch = {}
    interpreter = PDFPageInterpreterEx(rsrcmgr, device, obj_patch)
    if pages:
        total_pages = len(pages)
    else:
        total_pages = doc_zh.page_count

    parser = PDFParser(inf)
    doc = PDFDocument(parser)
    with tqdm.tqdm(total=total_pages) as progress:
        for pageno, page in enumerate(PDFPage.create_pages(doc)):
            if cancellation_event and cancellation_event.is_set():
                raise CancelledError("task cancelled")
            if pages and (pageno not in pages):
                continue
            progress.update()
            if callback:
                callback(progress)
            page.pageno = pageno
            fitz_page = doc_zh.load_page(page.pageno) if hasattr(doc_zh, "load_page") else doc_zh[page.pageno]
            pix = fitz_page.get_pixmap()
            image = np.frombuffer(pix.samples, np.uint8).reshape(
                pix.height, pix.width, 3
            )[:, :, ::-1]
            
            # 外部レイアウト JSON は pix（crop 相当）と shape が一致している必要がある。一致しないと
            # converter の layout[cy,cx] が誤分類し、オフライン NLLB 経路（事前 JSON）のみ配置が崩れる。
            layout_ok = False
            if layout_json_paths and pageno in layout_json_paths:
                layout_json_path = layout_json_paths[pageno]
                try:
                    box = load_layout_box_from_json_file(
                        layout_json_path, pix.height, pix.width
                    )
                    layout[page.pageno] = box
                    layout_ok = True
                except Exception as e:
                    logger.warning(
                        "Failed to load layout from JSON for page %s: %s", pageno, e
                    )

            if not layout_ok:
                if model is not None:
                    page_layout = model.predict(image, imgsz=int(pix.height / 32) * 32)[0]
                    # kdtree 是不可能 kdtree 的，不如直接渲染成图片，用空间换时间
                    box = np.ones((pix.height, pix.width))
                    h, w = box.shape
                    apply_translate_patch_layout_mask(box, page_layout, h, w)
                    if fork_layout_mask_extras_enabled():
                        box = reserve_caption_boxes_overlapping_figures(box, page_layout)
                        box = dilate_figure_reserved_mask(box, figure_mask_dilate_px())
                    layout[page.pageno] = box
                elif layout_json_paths and pageno in layout_json_paths:
                    raise ValueError(
                        f"Model is None and layout JSON unusable for page {pageno}"
                    )
                else:
                    raise ValueError(f"Model is None for page {pageno}")
            # 新建一个 xref 存放新指令流
            page.page_xref = doc_zh.get_new_xref()  # hack 插入页面的新 xref
            doc_zh.update_object(page.page_xref, "<<>>")
            doc_zh.update_stream(page.page_xref, b"")
            fitz_page = doc_zh.load_page(page.pageno) if hasattr(doc_zh, "load_page") else doc_zh[page.pageno]
            fitz_page.set_contents(page.page_xref)
            logger.warning("translate_patch: processing page %d", page.pageno)
            interpreter.process_page(page)
            logger.warning("translate_patch: page %d done, obj_patch size=%d", page.pageno, len(obj_patch))

    # TB-0281: judged once, at the end of the document: if the on-device bridge failed every segment it was
    # given (too few to trip the translator's early abort), the job fails instead of returning the source PDF.
    bridge_check = getattr(device.translator, "raise_if_bridge_never_succeeded", None)
    if bridge_check is not None:
        bridge_check()

    device.close()
    return obj_patch


def _fitz_colorspace_value(fitz_old_mod, lowercase: str, uppercase: str):
    """Return a Colorspace instance for utils.get_pixmap (needs .n, not bare int CS_*)."""
    existing = getattr(fitz_old_mod, lowercase, None)
    if existing is not None and hasattr(existing, "n"):
        return existing
    cs_const = getattr(fitz_old_mod, uppercase, None)
    if cs_const is None:
        return None
    colorspace_cls = getattr(fitz_old_mod, "Colorspace", None)
    if colorspace_cls is not None and isinstance(cs_const, int):
        try:
            return colorspace_cls(cs_const)
        except Exception:
            return cs_const
    return cs_const


def _fitz_ensure_colorspace_aliases(mod) -> None:
    for lowercase, uppercase in (
        ("csRGB", "CS_RGB"),
        ("csGRAY", "CS_GRAY"),
        ("csCMYK", "CS_CMYK"),
    ):
        value = _fitz_colorspace_value(mod, lowercase, uppercase)
        if value is not None:
            setattr(mod, lowercase, value)


_FITZ_DOCUMENT_UTILS = (
    "get_char_widths",
    "get_toc",
    "set_toc",
    "set_metadata",
    "get_page_pixmap",
    "subset_fonts",
    "xref_copy",
    "get_links",
)

_FITZ_PAGE_UTILS = (
    "get_pixmap",
    "get_text",
    "search_for",
    "get_image_info",
    "get_image_rects",
    "insert_image",
    "insert_text",
    "write_text",
    "apply_redactions",
)


def _fitz_apply_utils_patches(doc_cls, page_cls, umod) -> None:
    for name in _FITZ_DOCUMENT_UTILS:
        fn = getattr(umod, name, None)
        if fn is not None:
            setattr(doc_cls, name, fn)
    if page_cls is not None:
        for name in _FITZ_PAGE_UTILS:
            fn = getattr(umod, name, None)
            if fn is not None:
                setattr(page_cls, name, fn)


def _fitz_inject_colorspace_into_utils(umod, fitz_pkg, fitz_old_mod) -> None:
    for lowercase, uppercase in (
        ("csRGB", "CS_RGB"),
        ("csGRAY", "CS_GRAY"),
        ("csCMYK", "CS_CMYK"),
    ):
        value = getattr(fitz_pkg, lowercase, None)
        if value is None or not hasattr(value, "n"):
            value = _fitz_colorspace_value(fitz_old_mod, lowercase, uppercase)
        if value is not None:
            setattr(fitz_pkg, lowercase, value)
            setattr(umod, lowercase, value)


def _refresh_fitz_document_class() -> None:
    """Re-bind fitz.Document after iOS bootstrap; apply utils patches if __init__.pyc failed."""
    global Document, Font
    import sys

    try:
        import fitz as _fitz
    except Exception:
        return
    fitz_old_mod = sys.modules.get("fitz.fitz_old")
    if fitz_old_mod is not None:
        _fitz_ensure_colorspace_aliases(fitz_old_mod)
    for lowercase, uppercase in (
        ("csRGB", "CS_RGB"),
        ("csGRAY", "CS_GRAY"),
        ("csCMYK", "CS_CMYK"),
    ):
        value = getattr(_fitz, lowercase, None)
        if value is None or not hasattr(value, "n"):
            value = _fitz_colorspace_value(
                fitz_old_mod if fitz_old_mod is not None else _fitz, lowercase, uppercase
            )
        if value is not None:
            setattr(_fitz, lowercase, value)

    doc_cls = _fitz.Document
    page_cls = getattr(_fitz, "Page", None)
    needs_utils = not hasattr(doc_cls, "get_char_widths") or (
        page_cls is not None and not hasattr(page_cls, "get_pixmap")
    )
    if needs_utils:
        import importlib.util
        import os

        fitz_dir = _fitz.__path__[0]
        upyc = os.path.join(fitz_dir, "utils.pyc")
        if os.path.isfile(upyc):
            umod = sys.modules.get("fitz.utils")
            if umod is None:
                spec = importlib.util.spec_from_file_location(
                    "fitz.utils", upyc, submodule_search_locations=[fitz_dir]
                )
                umod = importlib.util.module_from_spec(spec)
                umod.__package__ = "fitz"
                sys.modules["fitz.utils"] = umod
                _fitz_inject_colorspace_into_utils(
                    umod, _fitz, fitz_old_mod if fitz_old_mod is not None else _fitz
                )
                spec.loader.exec_module(umod)
            _fitz_apply_utils_patches(doc_cls, page_cls, umod)
    Document = doc_cls
    Font = _fitz.Font


def translate_stream(
    stream: bytes,
    pages: Optional[list[int]] = None,
    lang_in: str = "",
    lang_out: str = "",
    service: str = "",
    thread: int = 0,
    vfont: str = "",
    vchar: str = "",
    callback: object = None,
    cancellation_event: asyncio.Event = None,
    model: OnnxModel = None,
    envs: Dict = None,
    prompt: Template = None,
    skip_subset_fonts: bool = False,
    ignore_cache: bool = False,
    layout_json_paths: Optional[Dict[int, str]] = None,
    **kwarg: Any,
):
    _refresh_fitz_document_class()
    font_list = [("tiro", None)]
    noto_bold_name = ""
    noto_bold = None

    validate_bundle_font_directory()
    warmed = warm_font_cache_from_bundle()
    if warmed:
        logger.info("pdf2zh: warmed %d font(s) from bundle into font cache", warmed)

    font_path = download_remote_fonts(lang_out.lower())
    if font_path is not None:
        noto_name = NOTO_NAME
        noto = Font(noto_name, font_path)
        font_list.append((noto_name, font_path))
        bold_path = download_remote_fonts_bold(lang_out.lower())
        if bold_path:
            noto_bold_name = NOTO_BOLD_NAME
            noto_bold = Font(noto_bold_name, bold_path)
            font_list.append((noto_bold_name, bold_path))
        logger.warning(
            "pdf2zh: translate_stream lang_out=%s embed_font=%s noto_name=%s bold=%s",
            lang_out,
            font_path,
            noto_name,
            bold_path or "(none)",
        )
    else:
        logger.warning(
            "pdf2zh: remote/bundle font unavailable for lang_out=%s; "
            "using built-in tiro only (CJK/Latin PDF text may mojibake)",
            lang_out,
        )
        noto_name = "tiro"
        noto = Font("tiro", None)
        font_path = ""

    doc_en = Document(stream=stream)
    stream = io.BytesIO()
    doc_en.save(stream)
    doc_zh = Document(stream=stream)
    page_count = doc_zh.page_count
    # font_list = [("GoNotoKurrent-Regular.ttf", font_path), ("tiro", None)]
    font_id = {}
    for page in doc_zh:
        for font in font_list:
            font_id[font[0]] = page.insert_font(font[0], font[1])
    xreflen = doc_zh.xref_length()
    for xref in range(1, xreflen):
        for label in ["Resources/", ""]:  # 可能是基于 xobj 的 res
            try:  # xref 读写可能出错
                font_res = doc_zh.xref_get_key(xref, f"{label}Font")
                target_key_prefix = f"{label}Font/"
                if font_res[0] == "xref":
                    resource_xref_id = re.search("(\\d+) 0 R", font_res[1]).group(1)
                    xref = int(resource_xref_id)
                    font_res = ("dict", doc_zh.xref_object(xref))
                    target_key_prefix = ""

                if font_res[0] == "dict":
                    for font in font_list:
                        target_key = f"{target_key_prefix}{font[0]}"
                        font_exist = doc_zh.xref_get_key(xref, target_key)
                        if font_exist[0] == "null":
                            doc_zh.xref_set_key(
                                xref,
                                target_key,
                                f"{font_id[font[0]]} 0 R",
                            )
            except Exception:
                pass

    fp = io.BytesIO()

    logger.debug("translate_stream: saving doc_zh to BytesIO before translate_patch")
    doc_zh.save(fp)
    logger.debug("translate_stream: calling translate_patch")
    obj_patch: dict = translate_patch(fp, **locals())
    logger.debug("translate_stream: translate_patch done, applying %d patches", len(obj_patch))

    for obj_id, ops_new in obj_patch.items():
        doc_zh.update_stream(obj_id, ops_new.encode())
    logger.debug("translate_stream: update_stream done")

    # (1) Original drawing is in ops_base (pdfinterp). (5) Subset when not --skip-subset-fonts.
    # iOS sets PDF2ZH_SKIP_DUAL_PDF=1 to avoid insert_file/move_page hang; mono still subsets like upstream mono path.
    skip_dual = _env_flag("PDF2ZH_SKIP_DUAL_PDF")
    subset_zh = _subset_fonts_safe(doc_zh, skip=skip_subset_fonts, label="doc_zh")

    if skip_dual:
        garbage = 3 if subset_zh else (1 if skip_subset_fonts else 3)
        mono_bytes = doc_zh.write(deflate=True, garbage=garbage, use_objstms=1)
        logger.debug(
            "translate_stream: mono-only path skip_dual=1 skip_subset=%s subset_ok=%s garbage=%s bytes=%d",
            skip_subset_fonts,
            subset_zh,
            garbage,
            len(mono_bytes),
        )
        return (mono_bytes, None)

    logger.debug("translate_stream: building dual PDF (insert_file + move_page)")
    doc_en.insert_file(doc_zh)
    for id in range(page_count):
        doc_en.move_page(page_count + id, id * 2 + 1)
    logger.debug("translate_stream: subset_fonts start")
    if not skip_subset_fonts:
        _subset_fonts_safe(doc_zh, skip=False, label="doc_zh")
        _subset_fonts_safe(doc_en, skip=False, label="doc_en")
    logger.debug("translate_stream: writing mono + dual PDFs")
    mono_bytes = doc_zh.write(deflate=True, garbage=3, use_objstms=1)
    dual_bytes = doc_en.write(deflate=True, garbage=3, use_objstms=1)
    logger.debug("translate_stream: write done mono=%d dual=%d", len(mono_bytes), len(dual_bytes))
    return (mono_bytes, dual_bytes)


def convert_to_pdfa(input_path, output_path):
    """
    Convert PDF to PDF/A format

    Args:
        input_path: Path to source PDF file
        output_path: Path to save PDF/A file
    """
    from pikepdf import Dictionary, Name, Pdf

    # Open the PDF file
    pdf = Pdf.open(input_path)

    # Add PDF/A conformance metadata
    metadata = {
        "pdfa_part": "2",
        "pdfa_conformance": "B",
        "title": pdf.docinfo.get("/Title", ""),
        "author": pdf.docinfo.get("/Author", ""),
        "creator": "PDF Math Translate",
    }

    with pdf.open_metadata() as meta:
        meta.load_from_docinfo(pdf.docinfo)
        meta["pdfaid:part"] = metadata["pdfa_part"]
        meta["pdfaid:conformance"] = metadata["pdfa_conformance"]

    # Create OutputIntent dictionary
    output_intent = Dictionary(
        {
            "/Type": Name("/OutputIntent"),
            "/S": Name("/GTS_PDFA1"),
            "/OutputConditionIdentifier": "sRGB IEC61966-2.1",
            "/RegistryName": "http://www.color.org",
            "/Info": "sRGB IEC61966-2.1",
        }
    )

    # Add output intent to PDF root
    if "/OutputIntents" not in pdf.Root:
        pdf.Root.OutputIntents = [output_intent]
    else:
        pdf.Root.OutputIntents.append(output_intent)

    # Save as PDF/A
    pdf.save(output_path, linearize=True)
    pdf.close()


def translate(
    files: list[str],
    output: str = "",
    pages: Optional[list[int]] = None,
    lang_in: str = "",
    lang_out: str = "",
    service: str = "",
    thread: int = 0,
    vfont: str = "",
    vchar: str = "",
    callback: object = None,
    compatible: bool = False,
    cancellation_event: asyncio.Event = None,
    model: OnnxModel = None,
    envs: Dict = None,
    prompt: Template = None,
    skip_subset_fonts: bool = False,
    ignore_cache: bool = False,
    **kwarg: Any,
):
    if not files:
        raise PDFValueError("No files to process.")

    missing_files = check_files(files)

    if missing_files:
        print("The following files do not exist:", file=sys.stderr)
        for file in missing_files:
            print(f"  {file}", file=sys.stderr)
        raise PDFValueError("Some files do not exist.")

    result_files = []

    for file in files:
        if type(file) is str and (
            file.startswith("http://") or file.startswith("https://")
        ):
            print("Online files detected, downloading...")
            try:
                r = requests.get(file, allow_redirects=True)
                if r.status_code == 200:
                    with tempfile.NamedTemporaryFile(
                        suffix=".pdf", delete=False
                    ) as tmp_file:
                        print(f"Writing the file: {file}...")
                        tmp_file.write(r.content)
                        file = tmp_file.name
                else:
                    r.raise_for_status()
            except Exception as e:
                raise PDFValueError(
                    f"Errors occur in downloading the PDF file. Please check the link(s).\nError:\n{e}"
                )
        filename = os.path.splitext(os.path.basename(file))[0]

        # If the commandline has specified converting to PDF/A format
        # --compatible / -cp
        if compatible:
            with tempfile.NamedTemporaryFile(
                suffix="-pdfa.pdf", delete=False
            ) as tmp_pdfa:
                print(f"Converting {file} to PDF/A format...")
                convert_to_pdfa(file, tmp_pdfa.name)
                doc_raw = open(tmp_pdfa.name, "rb")
                os.unlink(tmp_pdfa.name)
        else:
            doc_raw = open(file, "rb")
        s_raw = doc_raw.read()
        doc_raw.close()

        temp_dir = Path(tempfile.gettempdir())
        file_path = Path(file)
        try:
            if file_path.exists() and file_path.resolve().is_relative_to(
                temp_dir.resolve()
            ):
                file_path.unlink(missing_ok=True)
                logger.debug(f"Cleaned temp file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to clean temp file {file_path}", exc_info=True)

        s_mono, s_dual = translate_stream(
            s_raw,
            **locals(),
        )
        file_mono = Path(output) / f"{filename}-mono.pdf"
        file_dual = Path(output) / f"{filename}-dual.pdf"
        doc_mono = open(file_mono, "wb")
        doc_dual = open(file_dual, "wb")
        doc_mono.write(s_mono)
        doc_dual.write(s_dual)
        doc_mono.close()
        doc_dual.close()
        result_files.append((str(file_mono), str(file_dual)))

    return result_files


def download_remote_fonts(lang: str) -> Optional[str]:
    lang = lang.lower()
    # Prefer Go Noto Universal from the app bundle for every target language when present.
    # Noto Serif CJK OTF + Latin via has_glyph() alone caused mojibake on iOS for mixed scripts.
    gonoto_bundled = _try_font_from_bundle_dir("GoNotoKurrent-Regular.ttf")
    if gonoto_bundled:
        logger.warning(
            "pdf2zh: using bundled GoNoto universal font for lang=%s: %s",
            lang,
            gonoto_bundled,
        )
        return gonoto_bundled

    font_name = font_name_for_lang(lang, bold=False)

    bundled = _try_font_from_bundle_dir(font_name)
    if bundled:
        logger.warning("pdf2zh: using bundled font for lang=%s: %s", lang, bundled)
        return bundled

    # docker
    font_path = ConfigManager.get("NOTO_FONT_PATH", Path("/app", font_name).as_posix())
    if not Path(font_path).exists():
        try:
            resolved, _ = get_font_and_metadata(font_name)
            font_path = resolved.as_posix()
        except Exception as e:
            logger.warning(
                "Primary font fetch failed for %s: %s; trying public mirrors",
                font_name,
                e,
            )
            mirrored = _download_font_from_public_mirrors(font_name)
            if mirrored:
                font_path = mirrored
            else:
                logger.warning(
                    "No font available for %s; using built-in fallback",
                    font_name,
                )
                return None

    logger.info(f"use font: {font_path}")

    return font_path


def download_remote_fonts_bold(lang: str) -> Optional[str]:
    """Bold companion for ``download_remote_fonts`` (Go Noto or Noto Serif CJK Bold)."""
    lang = lang.lower()
    gonoto_bold = _try_font_from_bundle_dir("GoNotoKurrent-Bold.ttf")
    if gonoto_bold:
        return gonoto_bold

    font_name = font_name_for_lang(lang, bold=True)

    bundled = _try_font_from_bundle_dir(font_name)
    if bundled:
        return bundled

    font_path = ConfigManager.get("NOTO_FONT_PATH", Path("/app", font_name).as_posix())
    if not Path(font_path).exists():
        try:
            resolved, _ = get_font_and_metadata(font_name)
            font_path = resolved.as_posix()
        except Exception as e:
            logger.warning(
                "Bold font fetch failed for %s: %s; trying public mirrors",
                font_name,
                e,
            )
            mirrored = _download_font_from_public_mirrors(font_name)
            if mirrored:
                font_path = mirrored
            else:
                return None

    logger.info("use bold font: %s", font_path)
    return font_path
