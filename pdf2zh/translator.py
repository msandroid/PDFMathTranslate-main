import html
import json
import logging
import os
import re
import threading
import time
import unicodedata
from copy import copy
from string import Template
from typing import cast

try:
    import deepl
except ImportError:
    deepl = None

try:
    import ollama
except ImportError:
    ollama = None

try:
    import openai
except ImportError:
    openai = None

try:
    import requests
except ImportError:
    requests = None

try:
    import xinference_client
except ImportError:
    xinference_client = None

try:
    from azure.ai.translation.text import TextTranslationClient
    from azure.core.credentials import AzureKeyCredential
except ImportError:
    TextTranslationClient = None
    AzureKeyCredential = None

try:
    from tencentcloud.common import credential
    from tencentcloud.tmt.v20180321.models import (
        TextTranslateRequest,
        TextTranslateResponse,
    )
    from tencentcloud.tmt.v20180321.tmt_client import TmtClient
except ImportError:
    credential = None
    TextTranslateRequest = None
    TextTranslateResponse = None
    TmtClient = None

try:
    from pdf2zh.cache import TranslationCache
except ImportError:
    TranslationCache = None

try:
    from pdf2zh.config import ConfigManager
except ImportError:
    ConfigManager = None

try:
    from tenacity import retry, retry_if_exception_type
    from tenacity import stop_after_attempt
    from tenacity import wait_exponential
except ImportError:
    # Provide no-op fallbacks for tenacity decorators on iOS
    def retry(**kwargs):
        def decorator(func):
            return func
        return decorator
    def retry_if_exception_type(*args, **kwargs):
        return None
    def stop_after_attempt(*args, **kwargs):
        return None
    def wait_exponential(**kwargs):
        return None


logger = logging.getLogger(__name__)


def remove_control_characters(s):
    return "".join(ch for ch in s if unicodedata.category(ch)[0] != "C")


class TranslationBridgeError(RuntimeError):
    """An on-device Swift bridge (swift_*_translate) kept failing; the PDF job must fail, not return the source."""


# TB-0281: guards BaseTranslator._bridge_counts (segments are translated on a thread pool).
_BRIDGE_STATS_LOCK = threading.Lock()


class BaseTranslator:
    name = "base"
    envs = {}
    lang_map: dict[str, str] = {}
    CustomPrompt = False

    def __init__(self, lang_in: str, lang_out: str, model: str, ignore_cache: bool):
        lang_in = self.lang_map.get(lang_in.lower(), lang_in)
        lang_out = self.lang_map.get(lang_out.lower(), lang_out)
        self.lang_in = lang_in
        self.lang_out = lang_out
        self.model = model
        self.ignore_cache = ignore_cache

        if TranslationCache is not None:
            self.cache = TranslationCache(
                self.name,
                {
                    "lang_in": lang_in,
                    "lang_out": lang_out,
                    "model": model,
                },
            )
        else:
            self.cache = None

    def set_envs(self, envs):
        # Detach from self.__class__.envs
        # Cannot use self.envs = copy(self.__class__.envs)
        # because if set_envs called twice, the second call will override the first call
        self.envs = copy(self.envs)
        if ConfigManager is not None and ConfigManager.get_translator_by_name(self.name):
            self.envs = ConfigManager.get_translator_by_name(self.name)
        needUpdate = False
        for key in self.envs:
            if key in os.environ:
                self.envs[key] = os.environ[key]
                needUpdate = True
        if needUpdate and ConfigManager is not None:
            ConfigManager.set_translator_by_name(self.name, self.envs)
        if envs is not None:
            for key in envs:
                self.envs[key] = envs[key]
            if ConfigManager is not None:
                ConfigManager.set_translator_by_name(self.name, self.envs)

    def add_cache_impact_parameters(self, k: str, v):
        """
        Add parameters that affect the translation quality to distinguish the translation effects under different parameters.
        :param k: key
        :param v: value
        """
        if self.cache is not None:
            self.cache.add_params(k, v)

    def _is_untranslated_echo(self, text: str, translation) -> bool:
        """
        True when `translation` is just `text` echoed back for a real language pair.
        2026-10-05 PDF gate F06: such a value must never be served from or written to the cache,
        or a PDF can come back silently untranslated without the engine ever running.
        """
        if translation is None or translation != text:
            return False
        if str(self.lang_in).lower() == str(self.lang_out).lower():
            return False
        return any(ch.isalpha() for ch in text)

    # TB-0281: the on-device Swift bridges answer non-zero when the engine cannot translate (unsupported pair,
    # missing model, timeout). Returning the source text for every such segment made a PDF in which nothing was
    # translated come back as a success (macOS Apple: -1 for all 104 segments). An isolated failure still keeps
    # that segment's source text so the document can finish; once failures are not isolated, the job fails.
    # The counts belong to one translator instance, and TranslateConverter builds one per job (translate_patch
    # also calls reset_bridge_stats()), so nothing leaks between jobs in the app's long-lived interpreter.
    _BRIDGE_FAILURE_MIN = 3  # ratio rule: at least this many failures ...
    _BRIDGE_FAILURE_MAX_SHARE = 0.2  # ... and more than this share of the attempts ...
    _BRIDGE_RATIO_MIN_ATTEMPTS = 10  # ... once there are enough attempts for a share to mean anything
    _BRIDGE_NEVER_OK_ABORT = 5  # this many failures with no success yet: stop early, the engine is not working

    def reset_bridge_stats(self) -> None:
        with _BRIDGE_STATS_LOCK:
            self._bridge_counts = (0, 0)

    def _bridge_record(self, succeeded: bool) -> tuple:
        with _BRIDGE_STATS_LOCK:
            ok_n, failed_n = getattr(self, "_bridge_counts", (0, 0))
            if succeeded:
                ok_n += 1
            else:
                failed_n += 1
            self._bridge_counts = (ok_n, failed_n)
            return ok_n, failed_n

    def _bridge_ok(self, translated: str) -> str:
        """Count one segment the Swift bridge translated; returns `translated` unchanged."""
        self._bridge_record(True)
        return translated

    def _bridge_failures_not_isolated(self, ok_n: int, failed_n: int) -> bool:
        total = ok_n + failed_n
        if ok_n == 0 and failed_n >= self._BRIDGE_NEVER_OK_ABORT:
            return True
        return (
            total >= self._BRIDGE_RATIO_MIN_ATTEMPTS
            and failed_n >= self._BRIDGE_FAILURE_MIN
            and failed_n > total * self._BRIDGE_FAILURE_MAX_SHARE
        )

    def _bridge_failed(self, ret, text: str) -> str:
        """Count one bridge failure. Isolated: keep the source text. Otherwise raise TranslationBridgeError."""
        ok_n, failed_n = self._bridge_record(False)
        total = ok_n + failed_n
        if self._bridge_failures_not_isolated(ok_n, failed_n):
            raise TranslationBridgeError(
                "%s: on-device translation failed for %d of %d segments (bridge returned %s)"
                % (type(self).__name__, failed_n, total, ret)
            )
        logger.warning(
            "%s: segment kept untranslated (bridge returned %s; %d failed of %d so far)",
            type(self).__name__,
            ret,
            failed_n,
            total,
        )
        return text

    def raise_if_bridge_never_succeeded(self) -> None:
        """Called once at the end of the document (translate_patch): bridge failures with no success at all fail
        the job, even when there were too few segments to reach _BRIDGE_NEVER_OK_ABORT."""
        with _BRIDGE_STATS_LOCK:
            ok_n, failed_n = getattr(self, "_bridge_counts", (0, 0))
        if failed_n and not ok_n:
            raise TranslationBridgeError(
                "%s: on-device translation failed for all %d segments" % (type(self).__name__, failed_n)
            )

    def translate(self, text: str, ignore_cache: bool = False) -> str:
        """
        Translate the text, and the other part should call this method.
        :param text: text to translate
        :return: translated text
        """
        if self.cache is not None and not (self.ignore_cache or ignore_cache):
            cache = self.cache.get(text)
            if cache is not None and not self._is_untranslated_echo(text, cache):
                return cache

        translation = self.do_translate(text)
        if self.cache is not None and not self._is_untranslated_echo(text, translation):
            self.cache.set(text, translation)
        return translation

    def do_translate(self, text: str) -> str:
        """
        Actual translate text, override this method
        :param text: text to translate
        :return: translated text
        """
        raise NotImplementedError

    def prompt(
        self, text: str, prompt_template: Template | None = None
    ) -> list[dict[str, str]]:
        try:
            return [
                {
                    "role": "user",
                    "content": cast(Template, prompt_template).safe_substitute(
                        {
                            "lang_in": self.lang_in,
                            "lang_out": self.lang_out,
                            "text": text,
                        }
                    ),
                }
            ]
        except AttributeError:  # `prompt_template` is None
            pass
        except Exception:
            logging.exception("Error parsing prompt, use the default prompt.")

        return [
            {
                "role": "user",
                "content": (
                    "You are a professional, authentic machine translation engine. "
                    "Only Output the translated text, do not include any other text."
                    "\n\n"
                    f"Translate the following markdown source text to {self.lang_out}. "
                    "Keep the formula notation {v*} unchanged. "
                    "Output translation directly without any additional text."
                    "\n\n"
                    f"Source Text: {text}"
                    "\n\n"
                    "Translated Text:"
                ),
            },
        ]

    def __str__(self):
        return f"{self.name} {self.lang_in} {self.lang_out} {self.model}"

    def get_rich_text_left_placeholder(self, id: int):
        return f"<b{id}>"

    def get_rich_text_right_placeholder(self, id: int):
        return f"</b{id}>"

    def get_formular_placeholder(self, id: int):
        return self.get_rich_text_left_placeholder(
            id
        ) + self.get_rich_text_right_placeholder(id)


class GoogleRateLimitedError(RuntimeError):
    """Google Web answered 429 (or its /sorry/ block page). Not retried: the Swift caller falls back."""


class GoogleTranslator(BaseTranslator):
    name = "google"
    lang_map = {"zh": "zh-CN"}

    # translate.google.com/m rate-limits per source IP. Every GoogleTranslator in the process shares one
    # request clock, so the worker threads (and back-to-back pages and PDFs) never burst.
    _rate_lock = threading.Lock()
    _next_request_at = 0.0
    _min_interval_s = 0.35
    # After a 429 the IP stays blocked for a while; calling again only extends the block.
    _blocked_until = 0.0
    _default_block_s = 300.0

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model, ignore_cache)
        self.session = requests.Session()
        self.endpoint = "https://translate.google.com/m"
        self.headers = {
            "User-Agent": "Mozilla/4.0 (compatible;MSIE 6.0;Windows NT 5.1;SV1;.NET CLR 1.1.4322;.NET CLR 2.0.50727;.NET CLR 3.0.04506.30)"  # noqa: E501
        }

    @classmethod
    def _wait_for_request_slot(cls):
        with cls._rate_lock:
            now = time.monotonic()
            if now < cls._blocked_until:
                raise GoogleRateLimitedError(
                    f"Google Web is rate-limited for another {cls._blocked_until - now:.0f}s"
                )
            start_at = max(now, cls._next_request_at)
            cls._next_request_at = start_at + cls._min_interval_s
        delay = start_at - now
        if delay > 0:
            time.sleep(delay)

    @classmethod
    def _mark_rate_limited(cls, response):
        block_s = cls._default_block_s
        retry_after = response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            block_s = max(block_s, float(retry_after))
        with cls._rate_lock:
            cls._blocked_until = max(cls._blocked_until, time.monotonic() + block_s)
        logger.warning("GoogleTranslator: HTTP 429, pausing Google Web for %.0fs", block_s)

    def do_translate(self, text):
        # Runs with nothing to translate (formula placeholders padded with spaces, a lone bracket) skip the request.
        stripped = text.strip()
        if not stripped or not any(ch.isalnum() for ch in stripped):
            return text
        leading = text[: len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()):]
        query = stripped[:5000]  # google translate max length
        self._wait_for_request_slot()
        # (connect, read) seconds: without a timeout a stalled connection blocks the page forever.
        response = self.session.get(
            self.endpoint,
            params={"tl": self.lang_out, "sl": self.lang_in, "q": query},
            headers=self.headers,
            timeout=(10, 30),
        )
        if response.status_code == 429 or "/sorry/" in response.url:
            self._mark_rate_limited(response)
            raise GoogleRateLimitedError(f"Google Web returned {response.status_code} (rate limited)")
        re_result = re.findall(
            r'(?s)class="(?:t0|result-container)">(.*?)<', response.text
        )
        if response.status_code == 400:
            result = "IRREPARABLE TRANSLATION ERROR"
        else:
            response.raise_for_status()
            if not re_result:
                # A consent / "unusual traffic" page comes back as 200 without the result element.
                raise ValueError("Google Web response has no translation")
            result = html.unescape(re_result[0])
        return leading + remove_control_characters(result) + trailing


class MadladTranslator(BaseTranslator):
    """On-device MADLAD-400 translation via Swift bridge (iOS/macOS). Uses ctypes to call swift_madlad_translate."""

    name = "madlad"
    lang_map = {}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_madlad_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,  # input_path
                ctypes.c_char_p,  # output_path
                ctypes.c_char_p,  # lang_in
                ctypes.c_char_p,  # lang_out
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("MadladTranslator: Failed to load swift_madlad_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_madlad_translate. "
                "Ensure MadladTranslationBridge is compiled and sharedService is set."
            ) from e

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="madlad_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("MadladTranslator: swift_madlad_translate returned %s", ret)
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(remove_control_characters(f_out.read()))
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass


class NLLBTranslator(BaseTranslator):
    """On-device NLLB-200 translation via Swift bridge (iOS/macOS). Uses ctypes to call swift_nllb_translate. Used for Bodo (brx) with doclayout-yolo + pdf2zh."""

    name = "nllb"
    lang_map = {}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_nllb_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,  # input_path
                ctypes.c_char_p,  # output_path
                ctypes.c_char_p,  # lang_in
                ctypes.c_char_p,  # lang_out
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("NLLBTranslator: Failed to load swift_nllb_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_nllb_translate. "
                "Ensure NLLBTranslationBridge is compiled and sharedService is set."
            ) from e

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="nllb_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("NLLBTranslator: swift_nllb_translate returned %s", ret)
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(remove_control_characters(f_out.read()))
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass


class TranslategemmaTranslator(BaseTranslator):
    """On-device Google TranslateGemma GGUF only (not Gemma 3 1B IT QAT). ctypes: swift_translategemma_translate."""

    name = "translategemma"
    lang_map = {}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_translategemma_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,  # input_path
                ctypes.c_char_p,  # output_path
                ctypes.c_char_p,  # lang_in
                ctypes.c_char_p,  # lang_out
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("TranslategemmaTranslator: Failed to load swift_translategemma_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_translategemma_translate. "
                "Ensure Translategemma PDF bridge is compiled and the model is loaded on the bridge queue."
            ) from e

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="translategemma_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("TranslategemmaTranslator: swift_translategemma_translate returned %s", ret)
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(remove_control_characters(f_out.read()))
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass


class Gemma3ItQatPdfTranslator(BaseTranslator):
    """On-device Gemma 3 1B IT QAT GGUF (general IT), not Google TranslateGemma. ctypes: swift_gemma3_it_qat_pdf_translate."""

    name = "gemma3_it_qat_gguf"
    lang_map = {}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_gemma3_it_qat_pdf_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("Gemma3ItQatPdfTranslator: Failed to load swift_gemma3_it_qat_pdf_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_gemma3_it_qat_pdf_translate. "
                "Ensure Gemma3 IT QAT PDF bridge is compiled."
            ) from e

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="gemma3_it_qat_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("Gemma3ItQatPdfTranslator: swift_gemma3_it_qat_pdf_translate returned %s", ret)
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(remove_control_characters(f_out.read()))
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass


class HyMT2GgufPdfTranslator(BaseTranslator):
    """On-device Tencent Hy-MT2 1.8B GGUF. ctypes: swift_hy_mt2_pdf_translate."""

    name = "hy_mt2_gguf"
    lang_map = {}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_hy_mt2_pdf_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("HyMT2GgufPdfTranslator: Failed to load swift_hy_mt2_pdf_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_hy_mt2_pdf_translate. "
                "Ensure Hy-MT2 PDF bridge is compiled."
            ) from e

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="hy_mt2_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("HyMT2GgufPdfTranslator: swift_hy_mt2_pdf_translate returned %s", ret)
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(remove_control_characters(f_out.read()))
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass


class Lfm25GgufPdfTranslator(BaseTranslator):
    """On-device Liquid LFM2.5 1.2B Instruct GGUF (ChatML). ctypes: swift_lfm25_gguf_pdf_translate."""

    name = "lfm25_gguf"
    lang_map = {}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_lfm25_gguf_pdf_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("Lfm25GgufPdfTranslator: Failed to load swift_lfm25_gguf_pdf_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_lfm25_gguf_pdf_translate. "
                "Ensure LFM2.5 PDF bridge is compiled and the model is loaded on the bridge queue."
            ) from e

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="lfm25_gguf_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("Lfm25GgufPdfTranslator: swift_lfm25_gguf_pdf_translate returned %s", ret)
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(remove_control_characters(f_out.read()))
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass


class LiteRTLMPdfTranslator(BaseTranslator):
    """On-device LiteRT-LM (.litertlm). ctypes: swift_litert_lm_pdf_translate."""

    name = "litert_lm"
    lang_map = {}
    _ctypes_symbol = "swift_litert_lm_pdf_translate"
    _log_prefix = "LiteRTLMPdfTranslator"
    _temp_out_prefix = "litert_lm_out_"

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = getattr(main_program, self._ctypes_symbol)
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning(
                "%s: Failed to load %s: %s",
                self._log_prefix,
                self._ctypes_symbol,
                e,
            )
            raise RuntimeError(
                f"Could not find {self._ctypes_symbol}. "
                "Ensure LiteRT-LM PDF bridge is compiled and the model is loaded."
            ) from e

    def translate_stream(self, text_list: list) -> list:
        """Sequential on-device PDF segments (one ctypes bridge call per segment)."""
        if not text_list:
            return []
        results = list(text_list)
        to_translate = []
        for i, t in enumerate(text_list):
            if not t or not t.strip() or re.match(r"^\{v\d+\}$", t):
                continue
            if self.cache is not None and not self.ignore_cache:
                cached = self.cache.get(t)
                if cached is not None and not self._is_untranslated_echo(t, cached):
                    results[i] = cached
                    continue
            to_translate.append((i, t))
        if not to_translate:
            return results
        total = len(to_translate)
        logger.warning(
            "%s: translate_stream start segments=%d",
            self._log_prefix,
            total,
        )
        for seq, (i, original) in enumerate(to_translate, start=1):
            try:
                translated = self.do_translate(original)
            except TranslationBridgeError:
                raise  # TB-0281: failures are no longer isolated; do not return a source-language PDF
            except Exception as e:
                logger.error(
                    "%s: segment %d/%d failed: %s",
                    self._log_prefix,
                    seq,
                    total,
                    e,
                )
                translated = original
            results[i] = translated
            if self.cache is not None and not self._is_untranslated_echo(original, translated):
                self.cache.set(original, translated)
            if seq == 1 or seq == total or seq % 5 == 0:
                logger.warning(
                    "%s: translate_stream progress %d/%d",
                    self._log_prefix,
                    seq,
                    total,
                )
        logger.warning(
            "%s: translate_stream done segments=%d",
            self._log_prefix,
            total,
        )
        return results

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        logger.warning(
            "%s: do_translate textLen=%d lang_in=%s lang_out=%s",
            self._log_prefix,
            len(text),
            self.lang_in,
            self.lang_out,
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix=self._temp_out_prefix)
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error(
                        "%s: %s returned %s",
                        self._log_prefix,
                        self._ctypes_symbol,
                        ret,
                    )
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(remove_control_characters(f_out.read()))
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass


class Gemma4LiteRTLMPdfTranslator(LiteRTLMPdfTranslator):
    """Legacy pdf2zh service id for Gemma 4 E2B IT LiteRT-LM (alias bridge symbol)."""

    name = "gemma4_e2b_litert"
    _ctypes_symbol = "swift_gemma4_litert_lm_pdf_translate"
    _log_prefix = "Gemma4LiteRTLMPdfTranslator"
    _temp_out_prefix = "gemma4_litert_lm_out_"


class AppleTranslator(BaseTranslator):
    """On-device Apple Translation via Swift bridge (iOS/macOS). Uses ctypes to call swift_apple_translate."""

    name = "apple"
    lang_map = {}
    _APPLE_BATCH_SEP = "\n<<<APPLESEP>>>\n"

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None
        self._utf8_bridge_fn = None
        self._batch_bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_apple_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,  # input_path
                ctypes.c_char_p,  # output_path
                ctypes.c_char_p,  # lang_in
                ctypes.c_char_p,  # lang_out
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("AppleTranslator: Failed to load swift_apple_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_apple_translate. "
                "Ensure AppleTranslationBridge is compiled and bridgeService is set."
            ) from e

    def _get_utf8_bridge_function(self):
        if self._utf8_bridge_fn is not None:
            return self._utf8_bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_apple_translate_utf8
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._utf8_bridge_fn = fn
            return self._utf8_bridge_fn
        except (OSError, AttributeError):
            return None

    def _get_batch_bridge_function(self):
        if self._batch_bridge_fn is not None:
            return self._batch_bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_apple_translate_batch
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._batch_bridge_fn = fn
            return self._batch_bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("AppleTranslator: swift_apple_translate_batch not available: %s", e)
            return None

    def _call_utf8_bridge(self, text: str) -> str | None:
        utf8_fn = self._get_utf8_bridge_function()
        if utf8_fn is None:
            return None
        import ctypes
        raw = text.encode("utf-8")
        cap = max(len(raw) * 4 + 256, 4096)
        out_buf = ctypes.create_string_buffer(cap)
        ret = utf8_fn(
            raw,
            ctypes.c_int32(len(raw)),
            out_buf,
            ctypes.c_int32(cap),
            self.lang_in.encode("utf-8"),
            self.lang_out.encode("utf-8"),
        )
        if ret < 0:
            return None
        return out_buf.value[: ret].decode("utf-8")

    def _call_file_bridge(self, text: str) -> str:
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="apple_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("AppleTranslator: swift_apple_translate returned %s", ret)
                    return self._bridge_failed(ret, text)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return self._bridge_ok(f_out.read())
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass

    def _call_batch_bridge(self, texts: list) -> list:
        import tempfile
        import os
        batch_fn = self._get_batch_bridge_function()
        if batch_fn is None:
            raise RuntimeError("swift_apple_translate_batch not available")
        combined = self._APPLE_BATCH_SEP.join(texts)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(combined)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="apple_batch_out_")
            os.close(out_fd)
            try:
                ret = batch_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    raise RuntimeError("swift_apple_translate_batch returned %s" % ret)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    raw = f_out.read()
                parts = raw.split(self._APPLE_BATCH_SEP)
                if len(parts) != len(texts):
                    logger.warning(
                        "AppleTranslator: batch expected %d parts but got %d",
                        len(texts),
                        len(parts),
                    )
                return [remove_control_characters(p) for p in parts]
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        if translated := self._call_utf8_bridge(text):
            return remove_control_characters(self._bridge_ok(translated))
        # UTF-8 bridge missing or failed (-1, or output larger than the buffer): the file bridge counts the outcome.
        return remove_control_characters(self._call_file_bridge(text))

    def translate_stream(self, text_list: list) -> list:
        if not text_list:
            return []
        results = list(text_list)
        to_translate = []
        for i, t in enumerate(text_list):
            if not t or not t.strip() or re.match(r"^\{v\d+\}$", t):
                continue
            if self.cache is not None and not self.ignore_cache:
                cached = self.cache.get(t)
                if cached is not None and not self._is_untranslated_echo(t, cached):
                    results[i] = cached
                    continue
            to_translate.append((i, t))
        if not to_translate:
            return results
        try:
            translated_parts = self._call_batch_bridge([t for _, t in to_translate])
        except RuntimeError as e:
            logger.error(
                "AppleTranslator: batch failed; aborting PDF translation instead of writing source-language text: %s",
                e,
            )
            raise
        for idx, (i, original) in enumerate(to_translate):
            translated = translated_parts[idx] if idx < len(translated_parts) else original
            if not translated:
                translated = original
            results[i] = translated
            if self.cache is not None and not self._is_untranslated_echo(original, translated):
                self.cache.set(original, translated)
        return results


_MLKIT_BATCH_SEP = "\n<<<MLKITSEP>>>\n"


class MLKitTranslator(BaseTranslator):
    """On-device Google ML Kit translation via Swift bridge (iOS). Uses ctypes to call swift_mlkit_translate."""

    name = "mlkit"
    lang_map = {}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model or "", ignore_cache)
        self._bridge_fn = None
        self._batch_bridge_fn = None

    def _get_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_mlkit_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("MLKitTranslator: Failed to load swift_mlkit_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_mlkit_translate. "
                "Ensure MLKitTranslationBridge is compiled and offlineService is set."
            ) from e

    def _get_batch_bridge_function(self):
        if self._batch_bridge_fn is not None:
            return self._batch_bridge_fn
        import ctypes
        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_mlkit_translate_batch
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._batch_bridge_fn = fn
            return self._batch_bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("MLKitTranslator: swift_mlkit_translate_batch not available: %s", e)
            return None

    def _call_bridge(self, text: str) -> str:
        """Call swift_mlkit_translate for a single text string. Returns raw output before control-char removal."""
        import tempfile
        import os
        bridge_fn = self._get_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="mlkit_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("MLKitTranslator: swift_mlkit_translate returned %s", ret)
                    raise RuntimeError(
                        "On-device ML Kit translation failed (swift_mlkit_translate returned %s). "
                        "Check device logs for MLKitAdapter / MLKitBridge; ensure language packs are downloaded "
                        "and the app is not calling the bridge from the main thread." % (ret,)
                    )
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return f_out.read()
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass

    def _call_batch_bridge(self, texts: list) -> list:
        """Call swift_mlkit_translate_batch. All segments translated concurrently in a single main-thread round-trip."""
        import tempfile
        import os
        batch_fn = self._get_batch_bridge_function()
        if batch_fn is None:
            raise RuntimeError("swift_mlkit_translate_batch not available")
        combined = _MLKIT_BATCH_SEP.join(texts)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(combined)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="mlkit_batch_out_")
            os.close(out_fd)
            try:
                ret = batch_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("MLKitTranslator: swift_mlkit_translate_batch returned %s", ret)
                    raise RuntimeError("swift_mlkit_translate_batch returned %s" % ret)
                with open(output_path, "r", encoding="utf-8") as f_out:
                    raw = f_out.read()
                parts = raw.split(_MLKIT_BATCH_SEP)
                if len(parts) != len(texts):
                    logger.warning("MLKitTranslator: _call_batch_bridge expected %d parts but got %d", len(texts), len(parts))
                return [remove_control_characters(p) for p in parts]
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass

    def do_translate(self, text: str) -> str:
        if not text or not text.strip():
            return text
        return remove_control_characters(self._call_bridge(text))

    def translate_stream(self, text_list: list) -> list:
        """Translate all segments in a single Swift batch bridge call (concurrent on Swift side).

        Uses swift_mlkit_translate_batch which launches all translator.translate() calls at once
        on the main thread, waiting for all completions in a single RunLoop pump — much faster than
        per-segment sequential calls.
        """
        if not text_list:
            return []

        results = list(text_list)
        to_translate = []
        for i, t in enumerate(text_list):
            if not t or not t.strip() or re.match(r"^\{v\d+\}$", t):
                continue
            if self.cache is not None and not self.ignore_cache:
                cached = self.cache.get(t)
                if cached is not None and not self._is_untranslated_echo(t, cached):
                    results[i] = cached
                    continue
            to_translate.append((i, t))

        if not to_translate:
            return results

        try:
            translated_parts = self._call_batch_bridge([t for _, t in to_translate])
        except RuntimeError as e:
            logger.warning("MLKitTranslator: batch translate failed, falling back to per-segment: %s", e)
            for i, t in to_translate:
                try:
                    results[i] = self.do_translate(t)
                except Exception as inner_e:
                    logger.error("MLKitTranslator: segment %d translate failed: %s", i, inner_e)
            return results

        same_count = 0
        for idx, (i, original) in enumerate(to_translate):
            translated = translated_parts[idx] if idx < len(translated_parts) else original
            if not translated:
                logger.debug("MLKitTranslator: segment %d result empty, using original", idx)
                translated = original
            if translated == original and original.strip():
                same_count += 1
            results[i] = translated
            if self.cache is not None and not self._is_untranslated_echo(original, translated):
                self.cache.set(original, translated)

        if same_count > 0:
            logger.warning("MLKitTranslator: translate_stream %d/%d segments returned unchanged (possibly not translated)", same_count, len(to_translate))
        else:
            logger.debug("MLKitTranslator: translate_stream done %d segments all translated", len(to_translate))

        return results


class BingTranslator(BaseTranslator):
    # https://github.com/immersive-translate/old-immersive-translate/blob/6df13da22664bea2f51efe5db64c63aca59c4e79/src/background/translationService.js
    name = "bing"
    lang_map = {"zh": "zh-Hans"}

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        super().__init__(lang_in, lang_out, model, ignore_cache)
        self.session = requests.Session()
        self.endpoint = "https://www.bing.com/translator"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",  # noqa: E501
        }

    def find_sid(self):
        response = self.session.get(self.endpoint)
        response.raise_for_status()
        url = response.url[:-10]
        ig = re.findall(r"\"ig\":\"(.*?)\"", response.text)[0]
        iid = re.findall(r"data-iid=\"(.*?)\"", response.text)[-1]
        key, token = re.findall(
            r"params_AbusePreventionHelper\s=\s\[(.*?),\"(.*?)\",", response.text
        )[0]
        return url, ig, iid, key, token

    def do_translate(self, text):
        text = text[:1000]  # bing translate max length
        url, ig, iid, key, token = self.find_sid()
        response = self.session.post(
            f"{url}ttranslatev3?IG={ig}&IID={iid}",
            data={
                "fromLang": self.lang_in,
                "to": self.lang_out,
                "text": text,
                "token": token,
                "key": key,
            },
            headers=self.headers,
        )
        response.raise_for_status()
        return response.json()[0]["translations"][0]["text"]


class DeepLTranslator(BaseTranslator):
    # https://github.com/DeepLcom/deepl-python
    name = "deepl"
    envs = {
        "DEEPL_AUTH_KEY": None,
    }
    lang_map = {"zh": "zh-Hans"}

    def __init__(
        self, lang_in, lang_out, model, envs=None, ignore_cache=False, **kwargs
    ):
        self.set_envs(envs)
        super().__init__(lang_in, lang_out, model, ignore_cache)
        auth_key = self.envs["DEEPL_AUTH_KEY"]
        self.client = deepl.Translator(auth_key)

    def do_translate(self, text):
        response = self.client.translate_text(
            text, target_lang=self.lang_out, source_lang=self.lang_in
        )
        return response.text


class DeepLXTranslator(BaseTranslator):
    # https://deeplx.owo.network/endpoints/free.html
    name = "deeplx"
    envs = {
        "DEEPLX_ENDPOINT": "https://api.deepl.com/translate",
        "DEEPLX_ACCESS_TOKEN": None,
    }
    lang_map = {"zh": "zh-Hans"}

    def __init__(
        self, lang_in, lang_out, model, envs=None, ignore_cache=False, **kwargs
    ):
        self.set_envs(envs)
        super().__init__(lang_in, lang_out, model, ignore_cache)
        self.endpoint = self.envs["DEEPLX_ENDPOINT"]
        self.session = requests.Session()
        auth_key = self.envs["DEEPLX_ACCESS_TOKEN"]
        if auth_key:
            self.endpoint = f"{self.endpoint}?token={auth_key}"

    def do_translate(self, text):
        response = self.session.post(
            self.endpoint,
            json={
                "source_lang": self.lang_in,
                "target_lang": self.lang_out,
                "text": text,
            },
            verify=False,  # noqa: S506
        )
        response.raise_for_status()
        return response.json()["data"]


class OllamaTranslator(BaseTranslator):
    # https://github.com/ollama/ollama-python
    name = "ollama"
    envs = {
        "OLLAMA_HOST": "http://127.0.0.1:11434",
        "OLLAMA_MODEL": "gemma2",
    }
    CustomPrompt = True

    def __init__(
        self,
        lang_in: str,
        lang_out: str,
        model: str,
        envs=None,
        prompt: Template | None = None,
        ignore_cache=False,
    ):
        self.set_envs(envs)
        if not model:
            model = self.envs["OLLAMA_MODEL"]
        super().__init__(lang_in, lang_out, model, ignore_cache)
        self.options = {
            "temperature": 0,  # 随机采样可能会打断公式标记
            "num_predict": 2000,
        }
        self.client = ollama.Client(host=self.envs["OLLAMA_HOST"])
        self.prompt_template = prompt
        self.add_cache_impact_parameters("temperature", self.options["temperature"])

    def do_translate(self, text: str) -> str:
        if (max_token := len(text) * 5) > self.options["num_predict"]:
            self.options["num_predict"] = max_token

        response = self.client.chat(
            model=self.model,
            messages=self.prompt(text, self.prompt_template),
            options=self.options,
        )
        content = self._remove_cot_content(response.message.content or "")
        return content.strip()

    @staticmethod
    def _remove_cot_content(content: str) -> str:
        """Remove text content with the thought chain from the chat response

        :param content: Non-streaming text content
        :return: Text without a thought chain
        """
        return re.sub(r"^<think>.+?</think>", "", content, count=1, flags=re.DOTALL)


class XinferenceTranslator(BaseTranslator):
    # https://github.com/xorbitsai/inference
    name = "xinference"
    envs = {
        "XINFERENCE_HOST": "http://127.0.0.1:9997",
        "XINFERENCE_MODEL": "gemma-2-it",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        if not model:
            model = self.envs["XINFERENCE_MODEL"]
        super().__init__(lang_in, lang_out, model, ignore_cache)
        self.options = {"temperature": 0}  # 随机采样可能会打断公式标记
        self.client = xinference_client.RESTfulClient(self.envs["XINFERENCE_HOST"])
        self.prompttext = prompt
        self.add_cache_impact_parameters("temperature", self.options["temperature"])

    def do_translate(self, text):
        maxlen = max(2000, len(text) * 5)
        for model in self.model.split(";"):
            try:
                xf_model = self.client.get_model(model)
                xf_prompt = self.prompt(text, self.prompttext)
                xf_prompt = [
                    {
                        "role": "user",
                        "content": xf_prompt[0]["content"]
                        + "\n"
                        + xf_prompt[1]["content"],
                    }
                ]
                response = xf_model.chat(
                    generate_config=self.options,
                    messages=xf_prompt,
                )

                response = response["choices"][0]["message"]["content"].replace(
                    "<end_of_turn>", ""
                )
                if len(response) > maxlen:
                    raise Exception("Response too long")
                return response.strip()
            except Exception as e:
                print(e)
        raise Exception("All models failed")


class OpenAITranslator(BaseTranslator):
    # https://github.com/openai/openai-python
    name = "openai"
    envs = {
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
        "OPENAI_API_KEY": None,
        "OPENAI_MODEL": "gpt-4o-mini",
    }
    CustomPrompt = True

    def __init__(
        self,
        lang_in,
        lang_out,
        model,
        base_url=None,
        api_key=None,
        envs=None,
        prompt=None,
        ignore_cache=False,
    ):
        self.set_envs(envs)
        if not model:
            model = self.envs["OPENAI_MODEL"]
        super().__init__(lang_in, lang_out, model, ignore_cache)
        # Embedded iOS Python often has no openai package (openai=None) or a broken stub.
        openai_client_factory = (
            getattr(openai, "OpenAI", None) if openai is not None else None
        )
        self._use_swift_bridge = openai_client_factory is None
        self._bridge_fn = None
        self.prompttext = prompt
        think_filter_regex = r"^<think>.+?\n*(</think>|\n)*(</think>)\n*"
        self.think_filter_regex = re.compile(think_filter_regex, flags=re.DOTALL)
        if self._use_swift_bridge:
            return
        self.options = {"temperature": 0}  # 随机采样可能会打断公式标记
        self.client = openai_client_factory(
            base_url=base_url or self.envs["OPENAI_BASE_URL"],
            api_key=api_key or self.envs["OPENAI_API_KEY"],
        )
        self.add_cache_impact_parameters("temperature", self.options["temperature"])
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))
        self.add_cache_impact_parameters("think_filter_regex", think_filter_regex)

    def _get_swift_bridge_function(self):
        if self._bridge_fn is not None:
            return self._bridge_fn
        import ctypes

        try:
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_openai_pdf_translate
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            self._bridge_fn = fn
            return self._bridge_fn
        except (OSError, AttributeError) as e:
            logger.warning("OpenAITranslator: Failed to load swift_openai_pdf_translate: %s", e)
            raise RuntimeError(
                "Could not find swift_openai_pdf_translate. "
                "Ensure OpenAIPdfTranslationBridge is compiled and bridgeService is set."
            ) from e

    def _call_swift_file_bridge(self, text: str) -> str:
        import os
        import tempfile

        bridge_fn = self._get_swift_bridge_function()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            input_path = f_in.name
        try:
            out_fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="openai_out_")
            os.close(out_fd)
            try:
                ret = bridge_fn(
                    input_path.encode("utf-8"),
                    output_path.encode("utf-8"),
                    self.lang_in.encode("utf-8"),
                    self.lang_out.encode("utf-8"),
                )
                if ret != 0:
                    logger.error("OpenAITranslator: swift_openai_pdf_translate returned %s", ret)
                    raise RuntimeError(
                        "On-device OpenAI PDF translation failed (swift_openai_pdf_translate). "
                        "Check API key and network connectivity."
                    )
                with open(output_path, "r", encoding="utf-8") as f_out:
                    return f_out.read()
            finally:
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(input_path)
            except OSError:
                pass

    def do_translate(self, text) -> str:
        if self._use_swift_bridge:
            translated = self._call_swift_file_bridge(text)
            content = self.think_filter_regex.sub("", translated).strip()
            return remove_control_characters(content)
        response = self.client.chat.completions.create(
            model=self.model,
            **self.options,
            messages=self.prompt(text, self.prompttext),
        )
        if not response.choices:
            if hasattr(response, "error"):
                raise ValueError("Error response from Service", response.error)
        content = response.choices[0].message.content.strip()
        content = self.think_filter_regex.sub("", content).strip()
        return content

    def get_formular_placeholder(self, id: int):
        return "{{v" + str(id) + "}}"

    def get_rich_text_left_placeholder(self, id: int):
        return self.get_formular_placeholder(id)

    def get_rich_text_right_placeholder(self, id: int):
        return self.get_formular_placeholder(id + 1)


class AzureOpenAITranslator(BaseTranslator):
    name = "azure-openai"
    envs = {
        "AZURE_OPENAI_BASE_URL": None,  # e.g. "https://xxx.openai.azure.com"
        "AZURE_OPENAI_API_KEY": None,
        "AZURE_OPENAI_MODEL": "gpt-4o-mini",
        "AZURE_OPENAI_API_VERSION": "2024-06-01",  # default api version
    }
    CustomPrompt = True

    def __init__(
        self,
        lang_in,
        lang_out,
        model,
        base_url=None,
        api_key=None,
        envs=None,
        prompt=None,
        ignore_cache=False,
    ):
        self.set_envs(envs)
        base_url = self.envs["AZURE_OPENAI_BASE_URL"]
        if not model:
            model = self.envs["AZURE_OPENAI_MODEL"]
        api_version = self.envs.get("AZURE_OPENAI_API_VERSION", "2024-06-01")
        if api_key is None:
            api_key = self.envs["AZURE_OPENAI_API_KEY"]
        super().__init__(lang_in, lang_out, model, ignore_cache)
        self.options = {"temperature": 0}
        self.client = openai.AzureOpenAI(
            azure_endpoint=base_url,
            azure_deployment=model,
            api_version=api_version,
            api_key=api_key,
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("temperature", self.options["temperature"])
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))

    def do_translate(self, text) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            **self.options,
            messages=self.prompt(text, self.prompttext),
        )
        return response.choices[0].message.content.strip()


class ModelScopeTranslator(OpenAITranslator):
    name = "modelscope"
    envs = {
        "MODELSCOPE_BASE_URL": "https://api-inference.modelscope.cn/v1",
        "MODELSCOPE_API_KEY": None,
        "MODELSCOPE_MODEL": "Qwen/Qwen2.5-32B-Instruct",
    }
    CustomPrompt = True

    def __init__(
        self,
        lang_in,
        lang_out,
        model,
        base_url=None,
        api_key=None,
        envs=None,
        prompt=None,
        ignore_cache=False,
    ):
        self.set_envs(envs)
        base_url = "https://api-inference.modelscope.cn/v1"
        api_key = self.envs["MODELSCOPE_API_KEY"]
        if not model:
            model = self.envs["MODELSCOPE_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))


class ZhipuTranslator(OpenAITranslator):
    # https://bigmodel.cn/dev/api/thirdparty-frame/openai-sdk
    name = "zhipu"
    envs = {
        "ZHIPU_API_KEY": None,
        "ZHIPU_MODEL": "glm-4-flash",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://open.bigmodel.cn/api/paas/v4"
        api_key = self.envs["ZHIPU_API_KEY"]
        if not model:
            model = self.envs["ZHIPU_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))

    def do_translate(self, text) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                **self.options,
                messages=self.prompt(text, self.prompttext),
            )
        except openai.BadRequestError as e:
            if (
                json.loads(response.choices[0].message.content.strip())["error"]["code"]
                == "1301"
            ):
                return "IRREPARABLE TRANSLATION ERROR"
            raise e
        return response.choices[0].message.content.strip()


class SiliconTranslator(OpenAITranslator):
    # https://docs.siliconflow.cn/quickstart
    name = "silicon"
    envs = {
        "SILICON_API_KEY": None,
        "SILICON_MODEL": "Qwen/Qwen2.5-7B-Instruct",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://api.siliconflow.cn/v1"
        api_key = self.envs["SILICON_API_KEY"]
        if not model:
            model = self.envs["SILICON_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))


class X302AITranslator(OpenAITranslator):
    # https://doc.302.ai/
    name = "302ai"
    envs = {
        "X302AI_API_KEY": None,
        "X302AI_MODEL": "Gemma-7B",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://api.302.ai/v1"
        api_key = self.envs["X302AI_API_KEY"]
        if not model:
            model = self.envs["X302AI_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))


class GeminiTranslator(OpenAITranslator):
    # https://ai.google.dev/gemini-api/docs/openai
    name = "gemini"
    envs = {
        "GEMINI_API_KEY": None,
        "GEMINI_MODEL": "gemini-1.5-flash",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        api_key = self.envs["GEMINI_API_KEY"]
        if not model:
            model = self.envs["GEMINI_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt
        self.add_cache_impact_parameters("prompt", self.prompt("", self.prompttext))


class AzureTranslator(BaseTranslator):
    # https://github.com/Azure/azure-sdk-for-python
    # Global: https://api.cognitive.microsofttranslator.com + region (e.g. eastus)
    # China: https://api.translator.azure.cn + chinaeast2
    name = "azure"
    envs = {
        "AZURE_ENDPOINT": "https://api.translator.azure.cn",
        "AZURE_API_KEY": None,
        "AZURE_REGION": None,  # e.g. eastus for global; None/chinaeast2 for China
    }
    lang_map = {"zh": "zh-Hans"}

    def __init__(
        self, lang_in, lang_out, model, envs=None, ignore_cache=False, **kwargs
    ):
        self.set_envs(envs)
        super().__init__(lang_in, lang_out, model, ignore_cache)
        endpoint = self.envs.get("AZURE_ENDPOINT") or "https://api.translator.azure.cn"
        api_key = self.envs.get("AZURE_API_KEY")
        region = self.envs.get("AZURE_REGION")
        if region is None:
            region = "chinaeast2"  # default for China endpoint
        credential = AzureKeyCredential(api_key)
        self.client = TextTranslationClient(
            endpoint=endpoint, credential=credential, region=region
        )
        # https://github.com/Azure/azure-sdk-for-python/issues/9422
        logger = logging.getLogger("azure.core.pipeline.policies.http_logging_policy")
        logger.setLevel(logging.WARNING)

    def do_translate(self, text) -> str:
        response = self.client.translate(
            body=[text],
            from_language=self.lang_in,
            to_language=[self.lang_out],
        )
        translated_text = response[0].translations[0].text
        return translated_text


class TencentTranslator(BaseTranslator):
    # https://github.com/TencentCloud/tencentcloud-sdk-python
    name = "tencent"
    envs = {
        "TENCENTCLOUD_SECRET_ID": None,
        "TENCENTCLOUD_SECRET_KEY": None,
    }

    def __init__(
        self, lang_in, lang_out, model, envs=None, ignore_cache=False, **kwargs
    ):
        self.set_envs(envs)
        super().__init__(lang_in, lang_out, model)
        try:
            cred = credential.DefaultCredentialProvider().get_credential()
        except EnvironmentError:
            cred = credential.Credential(
                self.envs["TENCENTCLOUD_SECRET_ID"],
                self.envs["TENCENTCLOUD_SECRET_KEY"],
            )
        self.client = TmtClient(cred, "ap-beijing")
        self.req = TextTranslateRequest()
        self.req.Source = self.lang_in
        self.req.Target = self.lang_out
        self.req.ProjectId = 0

    def do_translate(self, text):
        self.req.SourceText = text
        resp: TextTranslateResponse = self.client.TextTranslate(self.req)
        return resp.TargetText


class AnythingLLMTranslator(BaseTranslator):
    name = "anythingllm"
    envs = {
        "AnythingLLM_URL": None,
        "AnythingLLM_APIKEY": None,
    }
    CustomPrompt = True

    def __init__(
        self, lang_out, lang_in, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        super().__init__(lang_out, lang_in, model, ignore_cache)
        self.api_url = self.envs["AnythingLLM_URL"]
        self.api_key = self.envs["AnythingLLM_APIKEY"]
        self.headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self.prompttext = prompt

    def do_translate(self, text):
        messages = self.prompt(text, self.prompttext)
        payload = {
            "message": messages,
            "mode": "chat",
            "sessionId": "translation_expert",
        }

        response = requests.post(
            self.api_url, headers=self.headers, data=json.dumps(payload)
        )
        response.raise_for_status()
        data = response.json()

        if "textResponse" in data:
            return data["textResponse"].strip()


class DifyTranslator(BaseTranslator):
    name = "dify"
    envs = {
        "DIFY_API_URL": None,  # 填写实际 Dify API 地址
        "DIFY_API_KEY": None,  # 替换为实际 API 密钥
    }

    def __init__(
        self, lang_out, lang_in, model, envs=None, ignore_cache=False, **kwargs
    ):
        self.set_envs(envs)
        super().__init__(lang_out, lang_in, model, ignore_cache)
        self.api_url = self.envs["DIFY_API_URL"]
        self.api_key = self.envs["DIFY_API_KEY"]

    def do_translate(self, text):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "inputs": {
                "lang_out": self.lang_out,
                "lang_in": self.lang_in,
                "text": text,
            },
            "response_mode": "blocking",
            "user": "translator-service",
        }

        # 向 Dify 服务器发送请求
        response = requests.post(
            self.api_url, headers=headers, data=json.dumps(payload)
        )
        response.raise_for_status()
        response_data = response.json()

        # 解析响应
        return response_data.get("answer", "")


class ArgosTranslator(BaseTranslator):
    name = "argos"

    def __init__(self, lang_in, lang_out, model, ignore_cache=False, **kwargs):
        try:
            import argostranslate.package
            import argostranslate.translate
        except ImportError:
            logger.warning(
                "argos-translate is not installed, if you want to use argostranslate, please install it. If you don't use argostranslate translator, you can safely ignore this warning."
            )
            raise
        super().__init__(lang_in, lang_out, model, ignore_cache)
        lang_in = self.lang_map.get(lang_in.lower(), lang_in)
        lang_out = self.lang_map.get(lang_out.lower(), lang_out)
        self.lang_in = lang_in
        self.lang_out = lang_out
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        try:
            available_package = list(
                filter(
                    lambda x: x.from_code == self.lang_in
                    and x.to_code == self.lang_out,
                    available_packages,
                )
            )[0]
        except Exception:
            raise ValueError(
                "lang_in and lang_out pair not supported by Argos Translate."
            )
        download_path = available_package.download()
        argostranslate.package.install_from_path(download_path)

    def translate(self, text: str, ignore_cache: bool = False):
        # Translate
        import argotranslate.translate  # noqa: F401

        installed_languages = (
            argostranslate.translate.get_installed_languages()  # noqa: F821
        )
        from_lang = list(filter(lambda x: x.code == self.lang_in, installed_languages))[
            0
        ]
        to_lang = list(filter(lambda x: x.code == self.lang_out, installed_languages))[
            0
        ]
        translation = from_lang.get_translation(to_lang)
        translatedText = translation.translate(text)
        return translatedText


class GrokTranslator(OpenAITranslator):
    # https://docs.x.ai/docs/overview#getting-started
    name = "grok"
    envs = {
        "GROK_API_KEY": None,
        "GROK_MODEL": "grok-2-1212",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://api.x.ai/v1"
        api_key = self.envs["GROK_API_KEY"]
        if not model:
            model = self.envs["GROK_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt


class GroqTranslator(OpenAITranslator):
    name = "groq"
    envs = {
        "GROQ_API_KEY": None,
        "GROQ_MODEL": "llama-3-3-70b-versatile",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://api.groq.com/openai/v1"
        api_key = self.envs["GROQ_API_KEY"]
        if not model:
            model = self.envs["GROQ_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt


class DeepseekTranslator(OpenAITranslator):
    name = "deepseek"
    envs = {
        "DEEPSEEK_API_KEY": None,
        "DEEPSEEK_MODEL": "deepseek-chat",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://api.deepseek.com/v1"
        api_key = self.envs["DEEPSEEK_API_KEY"]
        if not model:
            model = self.envs["DEEPSEEK_MODEL"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt


class OpenAIlikedTranslator(OpenAITranslator):
    name = "openailiked"
    envs = {
        "OPENAILIKED_BASE_URL": None,
        "OPENAILIKED_API_KEY": None,
        "OPENAILIKED_MODEL": None,
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        if self.envs["OPENAILIKED_BASE_URL"]:
            base_url = self.envs["OPENAILIKED_BASE_URL"]
        else:
            raise ValueError("The OPENAILIKED_BASE_URL is missing.")
        if not model:
            if self.envs["OPENAILIKED_MODEL"]:
                model = self.envs["OPENAILIKED_MODEL"]
            else:
                raise ValueError("The OPENAILIKED_MODEL is missing.")
        if self.envs["OPENAILIKED_API_KEY"] is None:
            api_key = "openailiked"
        else:
            api_key = self.envs["OPENAILIKED_API_KEY"]
        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt


class QwenMtTranslator(OpenAITranslator):
    """
    Use Qwen-MT model from Aliyun. it's designed for translating.
    Since Traditional Chinese is not yet supported by Aliyun. it will be also translated to Simplified Chinese, when it's selected.
    There's special parameters in the message to the server.
    """

    name = "qwen-mt"
    envs = {
        "ALI_MODEL": "qwen-mt-turbo",
        "ALI_API_KEY": None,
        "ALI_DOMAINS": "This sentence is extracted from a scientific paper. When translating, please pay close attention to the use of specialized troubleshooting terminologies and adhere to scientific sentence structures to maintain the technical rigor and precision of the original text.",
    }
    CustomPrompt = True

    def __init__(
        self, lang_in, lang_out, model, envs=None, prompt=None, ignore_cache=False
    ):
        self.set_envs(envs)
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        api_key = self.envs["ALI_API_KEY"]

        if not model:
            model = self.envs["ALI_MODEL"]

        super().__init__(
            lang_in,
            lang_out,
            model,
            base_url=base_url,
            api_key=api_key,
            ignore_cache=ignore_cache,
        )
        self.prompttext = prompt

    @staticmethod
    def lang_mapping(input_lang: str) -> str:
        """
        Mapping the language code to the language code that Aliyun Qwen-Mt model supports.
        Since all existings languagues codes used in gui.py are able to be mapped, the original
        languague code will not be checked.
        """
        langdict = {
            "zh": "Chinese",
            "zh-TW": "Chinese",
            "en": "English",
            "fr": "French",
            "de": "German",
            "ja": "Japanese",
            "ko": "Korean",
            "ru": "Russian",
            "es": "Spanish",
            "it": "Italian",
        }

        return langdict[input_lang]

    def do_translate(self, text) -> str:
        """
        Qwen-MT Model reqeust to send translation_options to the server.
        domains are options, but suggested. it must be in English.
        """
        translation_options = {
            "source_lang": self.lang_mapping(self.lang_in),
            "target_lang": self.lang_mapping(self.lang_out),
            "domains": self.envs["ALI_DOMAINS"],
        }
        response = self.client.chat.completions.create(
            model=self.model,
            **self.options,
            messages=[{"role": "user", "content": text}],
            extra_body={"translation_options": translation_options},
        )
        return response.choices[0].message.content.strip()
