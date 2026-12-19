import concurrent.futures
import logging
import re
import unicodedata
from enum import Enum
from string import Template
from typing import Dict

import numpy as np
from pdfminer.converter import PDFConverter
from pdfminer.layout import LTChar, LTFigure, LTLine, LTPage
from pdfminer.pdffont import PDFCIDFont, PDFUnicodeNotDefined
from pdfminer.pdfinterp import PDFGraphicState, PDFResourceManager
from pdfminer.utils import apply_matrix_pt, mult_matrix
import fitz
Font = fitz.Font
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_fixed

from pdf2zh.translator import (
    GoogleRateLimitedError,
    TranslationBridgeError,
    Gemma4LiteRTLMPdfTranslator,
    LiteRTLMPdfTranslator,
    Lfm25GgufPdfTranslator,
    Gemma3ItQatPdfTranslator,
    TranslategemmaTranslator,
    NLLBTranslator,
    MadladTranslator,
    MLKitTranslator,
    AppleTranslator,
    AnythingLLMTranslator,
    ArgosTranslator,
    AzureOpenAITranslator,
    AzureTranslator,
    BaseTranslator,
    BingTranslator,
    DeepLTranslator,
    DeepLXTranslator,
    DeepseekTranslator,
    DifyTranslator,
    GeminiTranslator,
    GoogleTranslator,
    GrokTranslator,
    GroqTranslator,
    ModelScopeTranslator,
    OllamaTranslator,
    OpenAIlikedTranslator,
    OpenAITranslator,
    QwenMtTranslator,
    SiliconTranslator,
    TencentTranslator,
    XinferenceTranslator,
    ZhipuTranslator,
    X302AITranslator,
)

log = logging.getLogger(__name__)


class PDFConverterEx(PDFConverter):
    def __init__(
        self,
        rsrcmgr: PDFResourceManager,
    ) -> None:
        PDFConverter.__init__(self, rsrcmgr, None, "utf-8", 1, None)

    def begin_page(self, page, ctm) -> None:
        # 重载替换 cropbox
        x0, y0, x1, y1 = page.cropbox
        x0, y0 = apply_matrix_pt(ctm, (x0, y0))
        x1, y1 = apply_matrix_pt(ctm, (x1, y1))
        mediabox = (0, 0, abs(x0 - x1), abs(y0 - y1))
        self.cur_item = LTPage(page.pageno, mediabox)

    def end_page(self, page):
        # 重载返回指令流
        return self.receive_layout(self.cur_item)

    def begin_figure(self, name, bbox, matrix) -> None:
        # 重载设置 pageid
        self._stack.append(self.cur_item)
        self.cur_item = LTFigure(name, bbox, mult_matrix(matrix, self.ctm))
        self.cur_item.pageid = self._stack[-1].pageid

    def end_figure(self, _: str) -> None:
        # 重载返回指令流
        fig = self.cur_item
        assert isinstance(self.cur_item, LTFigure), str(type(self.cur_item))
        self.cur_item = self._stack.pop()
        self.cur_item.add(fig)
        return self.receive_layout(fig)

    def render_char(
        self,
        matrix,
        font,
        fontsize: float,
        scaling: float,
        rise: float,
        cid: int,
        ncs,
        graphicstate: PDFGraphicState,
    ) -> float:
        # 重载设置 cid 和 font
        try:
            text = font.to_unichr(cid)
            assert isinstance(text, str), str(type(text))
        except PDFUnicodeNotDefined:
            text = self.handle_undefined_char(font, cid)
        textwidth = font.char_width(cid)
        textdisp = font.char_disp(cid)
        item = LTChar(
            matrix,
            font,
            fontsize,
            scaling,
            rise,
            text,
            textwidth,
            textdisp,
            ncs,
            graphicstate,
        )
        self.cur_item.add(item)
        item.cid = cid  # hack 插入原字符编码
        item.font = font  # hack 插入原字符字体
        return item.adv


class Paragraph:
    def __init__(self, y, x, x0, x1, y0, y1, size, brk):
        self.y: float = y  # 初始纵坐标
        self.x: float = x  # 初始横坐标
        self.x0: float = x0  # 左边界
        self.x1: float = x1  # 右边界
        self.y0: float = y0  # 上边界
        self.y1: float = y1  # 下边界
        self.size: float = size  # 字体大小
        self.brk: bool = brk  # 换行标记


def is_cjk_text_mark(ch: str) -> bool:
    """Kana/CJK marks that are text, not formula glyphs: ー (Lm), 々 (Lm), ゝゞ, ゛゜ (Sk), U+3000 (Zs), ｰ ﾞ ﾟ."""
    if not ch:
        return False
    o = ord(ch[0])
    return 0x3000 <= o <= 0x30FF or 0xFF00 <= o <= 0xFFEF


def fold_cjk_compat(s: str) -> str:
    """Map Kangxi / CJK radical and compatibility ideograph code points (⽔ U+2F54) to the unified ideograph (水).

    Fonts exported by macOS print often carry ToUnicode maps to these code points; machine translation
    treats them as symbols and drops or garbles the words they are in.
    """
    if not any(0x2E80 <= ord(c) <= 0x2FDF or 0xF900 <= ord(c) <= 0xFAFF for c in s):
        return s
    return "".join(
        _CJK_RADICAL_SUPPLEMENT.get(c) or (
            unicodedata.normalize("NFKC", c) if (0x2E80 <= ord(c) <= 0x2FDF or 0xF900 <= ord(c) <= 0xFAFF) else c
        )
        for c in s
    )


# CJK Radicals Supplement has no NFKC mapping; these Japanese forms show up in macOS-exported text
# ("最⻑ 2 時間" on the kettle manual came back as "up to <tofu> 2 hours").
_CJK_RADICAL_SUPPLEMENT = {
    "\u2ec4": "西", "\u2ec6": "角", "\u2ed1": "長", "\u2ed8": "青", "\u2edd": "食", "\u2ee4": "鬼",
    "\u2ee9": "黄", "\u2eeb": "斉", "\u2eed": "歯", "\u2eef": "竜", "\u2ef2": "亀",
}


# Line-breaking classes for reflow (simple kinsoku: these never start / end a line).
_NO_LINE_START = set("、。，．・：；？！ー゛゜ヽヾゝゞ々〻）〕］｝〉》」』】〙〗〟’”｠»,.;:!?)]}%")
_NO_LINE_END = set("（〔［｛〈《「『【〘〖〝‘“｟«([{")


def is_breakable_wide(ch: str) -> bool:
    """A line may break before and after a wide (CJK) character; Latin words stay whole."""
    return unicodedata.east_asian_width(ch) in ("W", "F")


# fmt: off
class TranslateConverter(PDFConverterEx):
    def __init__(
        self,
        rsrcmgr,
        vfont: str = None,
        vchar: str = None,
        thread: int = 0,
        layout={},
        lang_in: str = "",
        lang_out: str = "",
        service: str = "",
        noto_name: str = "",
        noto: Font = None,
        envs: Dict = None,
        prompt: Template = None,
        ignore_cache: bool = False,
    ) -> None:
        super().__init__(rsrcmgr)
        self.vfont = vfont
        self.vchar = vchar
        self.thread = thread
        self.layout = layout
        self.noto_name = noto_name
        self.noto = noto
        self.translator: BaseTranslator = None
        # e.g. "ollama:gemma2:9b" -> ["ollama", "gemma2:9b"]
        param = service.split(":", 1)
        service_name = param[0]
        service_model = param[1] if len(param) > 1 else None
        if not envs:
            envs = {}
        for translator in [Gemma4LiteRTLMPdfTranslator, LiteRTLMPdfTranslator, Lfm25GgufPdfTranslator, Gemma3ItQatPdfTranslator, TranslategemmaTranslator, NLLBTranslator, MadladTranslator, MLKitTranslator, AppleTranslator, GoogleTranslator, BingTranslator, DeepLTranslator, DeepLXTranslator, OllamaTranslator, XinferenceTranslator, AzureOpenAITranslator, OpenAITranslator, ZhipuTranslator, ModelScopeTranslator, SiliconTranslator, GeminiTranslator, AzureTranslator, TencentTranslator, DifyTranslator, AnythingLLMTranslator, ArgosTranslator, GrokTranslator, GroqTranslator, DeepseekTranslator, OpenAIlikedTranslator, QwenMtTranslator, X302AITranslator]:
            if service_name == translator.name:
                self.translator = translator(lang_in, lang_out, service_model, envs=envs, prompt=prompt, ignore_cache=ignore_cache)
        if not self.translator:
            raise ValueError("Unsupported translation service")

    def receive_layout(self, ltpage: LTPage):
        # 段落
        sstk: list[str] = []            # 段落文字栈
        pstk: list[Paragraph] = []      # 段落属性栈
        vbkt: int = 0                   # 段落公式括号计数
        # 公式组
        vstk: list[LTChar] = []         # 公式符号组
        vlstk: list[LTLine] = []        # 公式线条组
        vfix: float = 0                 # 公式纵向偏移
        # 公式组栈
        var: list[list[LTChar]] = []    # 公式符号组栈
        varl: list[list[LTLine]] = []   # 公式线条组栈
        varf: list[float] = []          # 公式纵向偏移栈
        vlen: list[float] = []          # 公式宽度栈
        # 全局
        lstk: list[LTLine] = []         # 全局线条栈
        xt: LTChar = None               # 上一个字符
        xt_cls: int = -1                # 上一个字符所属段落，保证无论第一个字符属于哪个类别都可以触发新段落
        vmax: float = ltpage.width / 4  # 行内公式最大宽度
        ops: str = ""                   # 渲染结果

        def vflag(font: str, char: str):    # 匹配公式（和角标）字体
            if isinstance(font, bytes):     # 不一定能 decode，直接转 str
                try:
                    font = font.decode('utf-8')  # 尝试使用 UTF-8 解码
                except UnicodeDecodeError:
                    font = ""
            font = font.split("+")[-1]      # 字体名截断
            if re.match(r"\(cid:", char):
                return True
            # 基于字体名规则的判定
            if self.vfont:
                if re.match(self.vfont, font):
                    return True
            else:
                if re.match(                                            # latex 字体
                    r"(CM[^R]|MS.M|XY|MT|BL|RM|EU|LA|RS|LINE|LCIRCLE|TeX-|rsfs|txsy|wasy|stmary|.*Mono|.*Code|.*Ital|.*Sym|.*Math)",
                    font,
                ):
                    return True
            # 基于字符集规则的判定
            if self.vchar:
                if re.match(self.vchar, char):
                    return True
            else:
                if (
                    char
                    and char != " "                                     # 非空格
                    and not is_cjk_text_mark(char)                      # ー・々・全角スペース等は本文（Lm/Zs でも公式にしない）
                    and (
                        unicodedata.category(char[0])
                        in ["Lm", "Mn", "Sk", "Sm", "Zl", "Zp", "Zs"]   # 文字修饰符、数学符号、分隔符号
                        or ord(char[0]) in range(0x370, 0x400)          # 希腊字母
                    )
                ):
                    return True
            return False

        ############################################################
        # A. 原文档解析
        for child in ltpage:
            if isinstance(child, LTChar):
                cur_v = False
                layout = self.layout[ltpage.pageid]
                # ltpage.height 可能是 fig 里面的高度，这里统一用 layout.shape
                h, w = layout.shape
                # 读取当前字符在 layout 中的类别
                cx, cy = np.clip(int(child.x0), 0, w - 1), np.clip(int(child.y0), 0, h - 1)
                cls = layout[cy, cx]
                # 锚定文档中 bullet 的位置
                if child.get_text() == "•":
                    cls = 0
                # 判定当前字符是否属于公式
                if (                                                                                        # 判定当前字符是否属于公式
                    cls == 0                                                                                # 1. 类别为保留区域
                    or (cls == xt_cls and len(sstk[-1].strip()) > 1 and child.size < pstk[-1].size * 0.79)  # 2. 角标字体，有 0.76 的角标和 0.799 的大写，这里用 0.79 取中，同时考虑首字母放大的情况
                    or vflag(child.fontname, child.get_text())                                              # 3. 公式字体
                    or (child.matrix[0] == 0 and child.matrix[3] == 0)                                      # 4. 垂直字体
                ):
                    cur_v = True
                # 判定括号组是否属于公式
                if not cur_v:
                    if vstk and child.get_text() == "(":
                        cur_v = True
                        vbkt += 1
                    if vbkt and child.get_text() == ")":
                        cur_v = True
                        vbkt -= 1
                if (                                                        # 判定当前公式是否结束
                    not cur_v                                               # 1. 当前字符不属于公式
                    or cls != xt_cls                                        # 2. 当前字符与前一个字符不属于同一段落
                    # or (abs(child.x0 - xt.x0) > vmax and cls != 0)        # 3. 段落内换行，可能是一长串斜体的段落，也可能是段内分式换行，这里设个阈值进行区分
                    # 禁止纯公式（代码）段落换行，直到文字开始再重开文字段落，保证只存在两种情况
                    # A. 纯公式（代码）段落（锚定绝对位置）sstk[-1]=="" -> sstk[-1]=="{v*}"
                    # B. 文字开头段落（排版相对位置）sstk[-1]!=""
                    or (sstk[-1] != "" and abs(child.x0 - xt.x0) > vmax)    # 因为 cls==xt_cls==0 一定有 sstk[-1]==""，所以这里不需要再判定 cls!=0
                ):
                    if vstk:
                        if (                                                # 根据公式右侧的文字修正公式的纵向偏移
                            not cur_v                                       # 1. 当前字符不属于公式
                            and cls == xt_cls                               # 2. 当前字符与前一个字符属于同一段落
                            and child.x0 > max([vch.x0 for vch in vstk])    # 3. 当前字符在公式右侧
                        ):
                            vfix = vstk[0].y0 - child.y0
                        if sstk[-1] == "":
                            xt_cls = -1 # 禁止纯公式段落（sstk[-1]=="{v*}"）的后续连接，但是要考虑新字符和后续字符的连接，所以这里修改的是上个字符的类别
                        sstk[-1] += f"{{v{len(var)}}}"
                        var.append(vstk)
                        varl.append(vlstk)
                        varf.append(vfix)
                        vstk = []
                        vlstk = []
                        vfix = 0
                # 当前字符不属于公式或当前字符是公式的第一个字符
                if not vstk:
                    if cls == xt_cls:               # 当前字符与前一个字符属于同一段落
                        if child.x0 > xt.x1 + 1:    # 添加行内空格
                            sstk[-1] += " "
                        elif child.x1 < xt.x0:      # 添加换行空格并标记原文段落存在换行
                            # CJK 行末と行頭の間には空白を入れない（"プレ ート" だと翻訳器が語を分断する）
                            prev_ch = sstk[-1][-1:] if sstk[-1] else ""
                            cur_ch = child.get_text()[:1]
                            if not (prev_ch and cur_ch and is_breakable_wide(prev_ch) and is_breakable_wide(cur_ch)):
                                sstk[-1] += " "
                            pstk[-1].brk = True
                    else:                           # 根据当前字符构建一个新的段落
                        sstk.append("")
                        pstk.append(Paragraph(child.y0, child.x0, child.x0, child.x0, child.y0, child.y1, child.size, False))
                if not cur_v:                                               # 文字入栈
                    if (                                                    # 根据当前字符修正段落属性
                        child.size > pstk[-1].size                          # 1. 当前字符比段落字体大
                        or len(sstk[-1].strip()) == 1                       # 2. 当前字符为段落第二个文字（考虑首字母放大的情况）
                    ) and child.get_text() != " ":                          # 3. 当前字符不是空格
                        pstk[-1].y -= child.size - pstk[-1].size            # 修正段落初始纵坐标，假设两个不同大小字符的上边界对齐
                        pstk[-1].size = child.size
                    sstk[-1] += child.get_text()
                else:                                                       # 公式入栈
                    if (                                                    # 根据公式左侧的文字修正公式的纵向偏移
                        not vstk                                            # 1. 当前字符是公式的第一个字符
                        and cls == xt_cls                                   # 2. 当前字符与前一个字符属于同一段落
                        and child.x0 > xt.x0                                # 3. 前一个字符在公式左侧
                    ):
                        vfix = child.y0 - xt.y0
                    vstk.append(child)
                # 更新段落边界，因为段落内换行之后可能是公式开头，所以要在外边处理
                pstk[-1].x0 = min(pstk[-1].x0, child.x0)
                pstk[-1].x1 = max(pstk[-1].x1, child.x1)
                pstk[-1].y0 = min(pstk[-1].y0, child.y0)
                pstk[-1].y1 = max(pstk[-1].y1, child.y1)
                # 更新上一个字符
                xt = child
                xt_cls = cls
            elif isinstance(child, LTFigure):   # 图表
                pass
            elif isinstance(child, LTLine):     # 线条
                layout = self.layout[ltpage.pageid]
                # ltpage.height 可能是 fig 里面的高度，这里统一用 layout.shape
                h, w = layout.shape
                # 读取当前线条在 layout 中的类别
                cx, cy = np.clip(int(child.x0), 0, w - 1), np.clip(int(child.y0), 0, h - 1)
                cls = layout[cy, cx]
                if vstk and cls == xt_cls:      # 公式线条
                    vlstk.append(child)
                else:                           # 全局线条
                    lstk.append(child)
            else:
                pass
        # 处理结尾
        if vstk:    # 公式出栈
            sstk[-1] += f"{{v{len(var)}}}"
            var.append(vstk)
            varl.append(vlstk)
            varf.append(vfix)
        log.debug("\n==========[VSTACK]==========\n")
        for id, v in enumerate(var):  # 计算公式宽度
            l = max([vch.x1 for vch in v]) - v[0].x0
            log.debug(f'< {l:.1f} {v[0].x0:.1f} {v[0].y0:.1f} {v[0].cid} {v[0].fontname} {len(varl[id])} > v{id} = {"".join([ch.get_text() for ch in v])}')
            vlen.append(l)

        ############################################################
        # B. 段落翻译
        log.debug("\n==========[SSTACK]==========\n")

        # Bounded: an unbounded retry turned a persistent failure (e.g. HTTP 429 from Google Web)
        # into a translation that never ends. After the last attempt the error reaches the caller.
        # A Google Web 429 is not retried at all: the blocked IP stays blocked, and the caller falls back.
        # TB-0281: neither is TranslationBridgeError; the bridge already gave up, and every retry would call it
        # again and count one more failure.
        @retry(
            wait=wait_fixed(1),
            stop=stop_after_attempt(3),
            retry=retry_if_not_exception_type((GoogleRateLimitedError, TranslationBridgeError)),
            reraise=True,
        )
        def worker(s: str):  # 多线程翻译
            if not s.strip() or re.match(r"^\{v\d+\}$", s):  # 空白和公式不翻译
                return s
            s = fold_cjk_compat(s)
            try:
                new = self.translator.translate(s)
                return new
            except BaseException as e:
                if log.isEnabledFor(logging.DEBUG):
                    log.exception(e)
                else:
                    log.exception(e, exc_info=False)
                # 2026-10-05 PDF gate F06: tag it so pdfinterp.do_Do re-raises it instead of keeping the form untranslated.
                try:
                    e.pdf2zh_translation_failed = True
                except Exception:
                    pass
                raise e
        # The first failure fails the job (worker re-raises it), so stop there: segments not yet started are
        # cancelled instead of each calling the translator (and, on-device, the Swift bridge) for nothing.
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.thread)
        try:
            futures = [executor.submit(worker, s) for s in sstk]
            for done in concurrent.futures.as_completed(futures):
                done.result()
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        executor.shutdown(wait=True)
        news = [f.result() for f in futures]
        # TB-0281: "every segment failed" is judged once per document (translate_patch), not per page, so a
        # cover page whose one segment hit a transient bridge error does not fail the whole job.

        ############################################################
        # C. 新文档排版
        def raw_string(fcur: str, cstk: str):  # 编码字符串
            if fcur == self.noto_name:
                return "".join(["%04x" % self.noto.has_glyph(ord(c)) for c in cstk])
            elif isinstance(self.fontmap[fcur], PDFCIDFont):  # 判断编码长度
                return "".join(["%04x" % ord(c) for c in cstk])
            else:
                return "".join(["%02x" % ord(c) for c in cstk])

        # 根据目标语言获取默认行距
        LANG_LINEHEIGHT_MAP = {
            "zh-cn": 1.4, "zh-tw": 1.4, "zh-hans": 1.4, "zh-hant": 1.4, "zh": 1.4,
            "ja": 1.1, "ko": 1.2, "en": 1.2, "ar": 1.0, "ru": 0.8, "uk": 0.8, "ta": 0.8
        }
        default_line_height = LANG_LINEHEIGHT_MAP.get(self.translator.lang_out.lower(), 1.1) # 小语种默认1.1
        _x, _y = 0, 0
        ops_list = []

        def gen_op_txt(font, size, x, y, rtxt):
            return f"/{font} {size:f} Tf 1 0 0 1 {x:f} {y:f} Tm [<{rtxt}>] TJ "

        def gen_op_line(x, y, xlen, ylen, linewidth):
            return f"ET q 1 0 0 1 {x:f} {y:f} cm [] 0 d 0 J {linewidth:f} w 0 0 m {xlen:f} {ylen:f} l S Q BT "

        # TB: translated text is often longer than the source (ja->en roughly 1.5-2x the width). The upstream loop
        # broke lines mid-word, never wrapped single-line paragraphs, and only tightened the line height, so long
        # text ran past the right edge (clipped) or into the next block (overlap). Reflow now breaks at word
        # boundaries, may use the free space down to the next block, and shrinks the font until the text fits.
        left_margin = min((p.x0 for p in pstk), default=0.0)
        page_w = float(getattr(ltpage, "width", 0.0) or 0.0)
        page_right = page_w - left_margin if page_w > 2 * left_margin else page_w

        def right_limit(idx: int) -> float:
            """Right edge a paragraph may use: its own box when it wraps in the source, else up to the next block."""
            p = pstk[idx]
            if p.brk:
                return p.x1
            limit = max(p.x1, page_right)
            for j, q in enumerate(pstk):
                if j != idx and q.x0 >= p.x1 - 0.5 and min(p.y1, q.y1) - max(p.y0, q.y0) > 0:
                    limit = min(limit, q.x0 - 0.5 * p.size)
            return max(p.x1, limit)

        def bottom_floor(idx: int) -> float:
            """Lowest y the paragraph's text may reach: the block below in the same column, or one box height."""
            p = pstk[idx]
            floor = p.y0 - max(p.y1 - p.y0, 2 * p.size)
            for j, q in enumerate(pstk):
                if j != idx and q.y1 <= p.y0 + 0.5 and min(p.x1, q.x1) - max(p.x0, q.x0) > 0:
                    floor = max(floor, q.y1 + 0.2 * p.size)
            return min(floor, p.y0)

        unit_adv_cache: dict = {}

        def font_and_unit_adv(ch: str):
            """Font id and advance at size 1 (advances scale linearly with the font size)."""
            hit = unit_adv_cache.get(ch)
            if hit is not None:
                return hit
            f = None
            try:
                if self.fontmap["tiro"].to_unichr(ord(ch)) == ch:
                    f = "tiro"  # 默认拉丁字体
            except Exception:
                pass
            if f is None:
                f = self.noto_name  # 默认非拉丁字体
            if f == self.noto_name:
                adv = self.noto.char_lengths(ch, 1.0)[0]
            else:
                adv = self.fontmap[f].char_width(ord(ch))
            unit_adv_cache[ch] = (f, adv)
            return f, adv

        def formula_adv(vid: int) -> float:
            mod = 0
            if var[vid][-1].get_text() and unicodedata.category(var[vid][-1].get_text()[0]) in ["Lm", "Mn", "Sk"]:  # 文字修饰符
                mod = var[vid][-1].width
            return vlen[vid] - mod

        def tokenize(new: str):
            """Split into break units: ['space'|'word'|'wide'|'v'|'open', [items]], item = ('c', ch) | ('v', vid)."""
            units: list = []
            ptr = 0
            while ptr < len(new):
                vy_regex = re.match(r"\{\s*v([\d\s]+)\}", new[ptr:], re.IGNORECASE)  # 匹配 {vn} 公式标记
                if vy_regex:
                    ptr += len(vy_regex.group(0))
                    try:
                        vid = int(vy_regex.group(1).replace(" ", ""))
                        vlen[vid]
                    except Exception:
                        continue  # 翻译器可能会自动补个越界的公式标记
                    if units and units[-1][0] == "open":
                        units[-1][0] = "v"
                        units[-1][1].append(("v", vid))
                    else:
                        units.append(["v", [("v", vid)]])
                    continue
                ch = new[ptr]
                ptr += 1
                it = ("c", ch)
                if ch.isspace():
                    units.append(["space", [("c", " ")]])
                elif ch in _NO_LINE_START and units and units[-1][0] != "space":
                    units[-1][1].append(it)
                elif units and units[-1][0] == "open":
                    units[-1][1].append(it)
                    units[-1][0] = "wide" if is_breakable_wide(ch) else "word"
                elif ch in _NO_LINE_END:
                    units.append(["open", [it]])
                elif is_breakable_wide(ch):
                    units.append(["wide", [it]])
                elif units and units[-1][0] == "word":
                    units[-1][1].append(it)
                else:
                    units.append(["word", [it]])
            return units

        def item_adv(it, s: float) -> float:
            if it[0] == "v":
                return formula_adv(it[1])
            return font_and_unit_adv(it[1])[1] * s

        def flow(units, s: float, x_first: float, x_left: float, right: float):
            """Greedy line breaking at size s. Returns lines of (item, x)."""
            tol = 0.1 * s
            lines: list = []
            line: list = []
            cx = x_first
            ink = False
            for kind, its in units:
                widths = [item_adv(it, s) for it in its]
                uw = sum(widths)
                if kind == "space":
                    if not ink and lines:  # 消除段落换行空格
                        continue
                    line.append((its[0], cx))
                    cx += uw
                    continue
                if ink and cx + uw > right + tol:
                    lines.append(line)
                    line, cx, ink = [], x_left, False
                if cx + uw > right + tol and len(its) > 1:  # longer than a whole line: break inside the word
                    for it, w in zip(its, widths):
                        if ink and cx + w > right + tol:
                            lines.append(line)
                            line, cx, ink = [], x_left, False
                        line.append((it, cx))
                        cx += w
                        ink = True
                    continue
                for it, w in zip(its, widths):
                    line.append((it, cx))
                    cx += w
                ink = True
            lines.append(line)
            while len(lines) > 1 and not any(it[0] == "v" or not it[1].isspace() for it, _ in lines[-1]):
                lines.pop()
            return lines

        def emit(lines, s: float) -> list:
            ops_vals: list = []
            text_seen = False
            for lidx, line in enumerate(lines):
                cstk = ""
                fcur = None
                tx = 0.0

                def flush():
                    if cstk:
                        ops_vals.append({
                            "type": OpType.TEXT,
                            "font": fcur,
                            "size": s,
                            "x": tx,
                            "dy": 0,
                            "rtxt": raw_string(fcur, cstk),
                            "lidx": lidx,
                        })

                for it, ix in line:
                    if it[0] == "v":  # 插入公式
                        flush()
                        cstk, fcur = "", None
                        vid = it[1]
                        fix = varf[vid] if text_seen else 0  # 段落内公式修正纵向偏移
                        for vch in var[vid]:  # 排版公式字符
                            vc = chr(vch.cid)
                            ops_vals.append({
                                "type": OpType.TEXT,
                                "font": self.fontid[vch.font],
                                "size": vch.size,
                                "x": ix + vch.x0 - var[vid][0].x0,
                                "dy": fix + vch.y0 - var[vid][0].y0,
                                "rtxt": raw_string(self.fontid[vch.font], vc),
                                "lidx": lidx,
                            })
                        for l in varl[vid]:  # 排版公式线条
                            if l.linewidth < 5:  # hack 有的文档会用粗线条当图片背景
                                ops_vals.append({
                                    "type": OpType.LINE,
                                    "x": l.pts[0][0] + ix - var[vid][0].x0,
                                    "dy": l.pts[0][1] + fix - var[vid][0].y0,
                                    "linewidth": l.linewidth,
                                    "xlen": l.pts[1][0] - l.pts[0][0],
                                    "ylen": l.pts[1][1] - l.pts[0][1],
                                    "lidx": lidx,
                                })
                        continue
                    ch = it[1]
                    f = font_and_unit_adv(ch)[0]
                    if f != fcur or not cstk:
                        flush()
                        cstk, fcur, tx = "", f, ix
                    cstk += ch
                    text_seen = True
                flush()
            return ops_vals

        for id, new in enumerate(news):
            p = pstk[id]
            y: float = p.y                              # 段落初始纵坐标
            size: float = p.size                        # 段落字体大小
            log.debug(f"< {y} {p.x} {p.x0} {p.x1} {size} {p.brk} > {sstk[id]} | {new}")
            units = tokenize(new)
            right = right_limit(id)
            room = p.y1 - bottom_floor(id)              # 可用高度（原段落高度 + 下方空白）
            has_text = any(it[0] == "c" and not it[1].isspace() for _, its in units for it in its)
            chosen = None
            for scale in ((1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6) if has_text else (1.0,)):
                s = size * scale
                lines = flow(units, s, p.x, p.x0, right)
                line_height = default_line_height
                while len(lines) * s * line_height > room and line_height > 1.0 + 1e-6:
                    line_height = max(1.0, line_height - 0.05)
                chosen = (s, lines, line_height)
                if len(lines) == 1 or len(lines) * s * line_height <= room + 1e-3:
                    break
            s, lines, line_height = chosen
            y_top = y + (size - s)                      # 缩小字号时保持段落上边界
            for vals in emit(lines, s):
                if vals["type"] == OpType.TEXT:
                    ops_list.append(gen_op_txt(vals["font"], vals["size"], vals["x"], vals["dy"] + y_top - vals["lidx"] * s * line_height, vals["rtxt"]))
                elif vals["type"] == OpType.LINE:
                    ops_list.append(gen_op_line(vals["x"], vals["dy"] + y_top - vals["lidx"] * s * line_height, vals["xlen"], vals["ylen"], vals["linewidth"]))

        for l in lstk:  # 排版全局线条
            if l.linewidth < 5:  # hack 有的文档会用粗线条当图片背景
                ops_list.append(gen_op_line(l.pts[0][0], l.pts[0][1], l.pts[1][0] - l.pts[0][0], l.pts[1][1] - l.pts[0][1], l.linewidth))

        ops = f"BT {''.join(ops_list)}ET "
        return ops


class OpType(Enum):
    TEXT = "text"
    LINE = "line"
