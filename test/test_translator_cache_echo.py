"""2026-10-05 PDF gate F06: a cached "translation" equal to its source must never reach the PDF."""

import os
import unittest

os.environ.setdefault("PDF2ZH_DISABLE_SQLITE_CACHE", "1")  # in-memory cache, as on iOS

from pdf2zh.translator import BaseTranslator  # noqa: E402


class EchoThenFailTranslator(BaseTranslator):
    """Echoes the input once (a failed engine), then raises like Google Web during a 429 cooldown."""

    name = "echo_then_fail"

    def __init__(self, lang_in="en", lang_out="ja"):
        super().__init__(lang_in, lang_out, "", False)
        self.calls = 0

    def do_translate(self, text):
        self.calls += 1
        if self.calls == 1:
            return text
        raise RuntimeError("rate limited")


class TestTranslatorCacheEcho(unittest.TestCase):
    def test_echo_is_not_stored(self):
        t = EchoThenFailTranslator()
        self.assertEqual(t.translate("Hello world"), "Hello world")
        self.assertIsNone(t.cache.get("Hello world"))
        with self.assertRaises(RuntimeError):
            t.translate("Hello world")

    def test_echo_already_in_cache_is_a_miss(self):
        t = EchoThenFailTranslator()
        t.calls = 1  # skip the echo; the engine now fails
        t.cache.set("Hello world", "Hello world")
        with self.assertRaises(RuntimeError):
            t.translate("Hello world")

    def test_real_translation_is_cached(self):
        t = EchoThenFailTranslator()
        t.cache.set("Hello", "こんにちは")
        t.calls = 1
        self.assertEqual(t.translate("Hello"), "こんにちは")

    def test_text_without_letters_and_same_language_keep_echo(self):
        t = EchoThenFailTranslator()
        self.assertEqual(t.translate("12 + 3 = 15"), "12 + 3 = 15")
        self.assertEqual(t.cache.get("12 + 3 = 15"), "12 + 3 = 15")
        same = EchoThenFailTranslator("en", "en")
        self.assertEqual(same.translate("Hello"), "Hello")
        self.assertEqual(same.cache.get("Hello"), "Hello")


if __name__ == "__main__":
    unittest.main()
