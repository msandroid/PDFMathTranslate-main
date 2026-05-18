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
from pdf2zh.doclayout import OnnxModel
from pdf2zh.pdfinterp import PDFPageInterpreterEx

from pdf2zh.config import ConfigManager
from babeldoc.assets.assets import get_font_and_metadata

NOTO_NAME = "noto"

logger = logging.getLogger(__name__)

# Public mirrors when Hugging Face / babeldoc asset fetch fails (401, timeout, etc.).
# CJK: notofonts/noto-cjk uses NotoSerifCJK* names; cache file keeps pdf2zh's expected basename.
_FONT_PUBLIC_URLS: Dict[str, list[str]] = {
    "GoNotoKurrent-Regular.ttf": [
        "https://github.com/satbyy/go-noto-universal/releases/download/v7.0/GoNotoKurrent-Regular.ttf",
    ],
    # True OTF basenames (mirror bytes are OpenType CJK). Legacy SourceHan*.ttf keys kept for older bundles.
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
    "SourceHanSerifJP-Regular.ttf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/Japanese/NotoSerifCJKjp-Regular.otf",
    ],
    "SourceHanSerifCN-Regular.ttf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf",
    ],
    "SourceHanSerifTW-Regular.ttf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/TraditionalChinese/NotoSerifCJKtc-Regular.otf",
    ],
    "SourceHanSerifKR-Regular.ttf": [
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/Korean/NotoSerifCJKkr-Regular.otf",
    ],
}

# Older app bundles may still ship legacy basenames; try these after the canonical name.
_LEGACY_BUNDLE_FONT_ALIASES: Dict[str, tuple[str, ...]] = {
    "NotoSerifCJKjp-Regular.otf": ("SourceHanSerifJP-Regular.ttf",),
    "NotoSerifCJKsc-Regular.otf": ("SourceHanSerifCN-Regular.ttf",),
    "NotoSerifCJKtc-Regular.otf": ("SourceHanSerifTW-Regular.ttf",),
    "NotoSerifCJKkr-Regular.otf": ("SourceHanSerifKR-Regular.ttf",),
}


def _pdf2zh_font_cache_dir() -> Path:
    base = os.environ.get("PDF2ZH_FONT_CACHE_DIR", "").strip()
    if base:
        p = Path(base)
        p.mkdir(parents=True, exist_ok=True)
        return p
    d = Path.home() / "Library" / "Caches" / "TranslateBlue" / "pdf2zh_fonts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _try_font_from_bundle_dir(font_name: str) -> Optional[str]:
    bundle_dir = os.environ.get("PDF2ZH_BUNDLE_FONTS_DIR", "").strip()
    if not bundle_dir:
        return None
    names_to_try = (font_name,) + _LEGACY_BUNDLE_FONT_ALIASES.get(font_name, ())
    for name in names_to_try:
        cand = Path(bundle_dir) / name
        if cand.is_file():
            logger.info("Using bundled pdf2zh font: %s", cand)
            return cand.as_posix()
    return None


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

noto_list = [
    "am",  # Amharic
    "ar",  # Arabic
    "bn",  # Bengali
    "brx",  # Bodo (Devanagari script)
    "bg",  # Bulgarian
    "chr",  # Cherokee
    "el",  # Greek
    "gu",  # Gujarati
    "iw",  # Hebrew
    "hi",  # Hindi
    "kn",  # Kannada
    "ml",  # Malayalam
    "mr",  # Marathi
    "ru",  # Russian
    "sr",  # Serbian
    "ta",  # Tamil
    "te",  # Telugu
    "th",  # Thai
    "ur",  # Urdu
    "uk",  # Ukrainian
]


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
    embed_path = ""
    if kwarg:
        fp = kwarg.get("font_path")
        if fp:
            embed_path = str(fp)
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
        embed_font_path=embed_path,
    )

    assert device is not None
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
            pix = doc_zh[page.pageno].get_pixmap()
            image = np.frombuffer(pix.samples, np.uint8).reshape(
                pix.height, pix.width, 3
            )[:, :, ::-1]
            
            # 外部レイアウト JSON は pix（crop 相当）と shape が一致している必要がある。一致しないと
            # converter の layout[cy,cx] が誤分類し、オフライン NLLB 経路（事前 JSON）のみ配置が崩れる。
            layout_ok = False
            if layout_json_paths and pageno in layout_json_paths:
                layout_json_path = layout_json_paths[pageno]
                try:
                    with open(layout_json_path, "r") as f:
                        box_array = json.load(f)
                    box = np.array(box_array, dtype=np.int32)
                    if box.shape == (pix.height, pix.width):
                        layout[page.pageno] = box
                        layout_ok = True
                    else:
                        logger.warning(
                            "Layout JSON shape %s does not match pixmap (%d, %d) for page %s; "
                            "using model inference",
                            box.shape,
                            pix.height,
                            pix.width,
                            pageno,
                        )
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
                    vcls = [
                        "abandon",
                        "figure",
                        "table",
                        "isolate_formula",
                        "formula_caption",
                    ]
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
            doc_zh[page.pageno].set_contents(page.page_xref)
            logger.debug("translate_patch: processing page %d", page.pageno)
            interpreter.process_page(page)
            logger.debug("translate_patch: page %d done, obj_patch size=%d", page.pageno, len(obj_patch))

    device.close()
    return obj_patch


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
    font_list = [("tiro", None)]

    font_path = download_remote_fonts(lang_out.lower())
    if font_path is not None:
        noto_name = NOTO_NAME
        noto = Font(noto_name, font_path)
        font_list.append((noto_name, font_path))
        logger.warning(
            "pdf2zh: translate_stream lang_out=%s embed_font=%s noto_name=%s",
            lang_out,
            font_path,
            noto_name,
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

    # On iOS (skip_subset_fonts=True), skip dual-page document construction and subset_fonts.
    # doc_en.insert_file / move_page / doc_en.write can hang on iOS due to fitz C-extension
    # behavior under the Python GIL held by a Task.detached thread.
    # garbage=1 (remove unused objects only) is used instead of garbage=3 to reduce memory
    # pressure and processing time on iOS.
    if skip_subset_fonts:
        logger.debug("translate_stream: skip_subset_fonts=True, skipping dual PDF and subset_fonts; writing mono only")
        mono_bytes = doc_zh.write(deflate=True, garbage=1, use_objstms=1)
        logger.debug("translate_stream: doc_zh.write done, mono_bytes=%d", len(mono_bytes))
        return (mono_bytes, None)

    logger.debug("translate_stream: building dual PDF (insert_file + move_page)")
    doc_en.insert_file(doc_zh)
    for id in range(page_count):
        doc_en.move_page(page_count + id, id * 2 + 1)
    logger.debug("translate_stream: subset_fonts start")
    doc_zh.subset_fonts(fallback=True)
    doc_en.subset_fonts(fallback=True)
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

    LANG_NAME_MAP = {
        **{la: "GoNotoKurrent-Regular.ttf" for la in noto_list},
        **{
            la: f"NotoSerifCJK{suffix}-Regular.otf"
            for suffix, langs in {
                "sc": ["zh-cn", "zh-hans", "zh"],
                "tc": ["zh-tw", "zh-hant"],
                "jp": ["ja"],
                "kr": ["ko"],
            }.items()
            for la in langs
        },
    }
    font_name = LANG_NAME_MAP.get(lang, "GoNotoKurrent-Regular.ttf")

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
