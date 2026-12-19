"""Regression guards for ja->en PDF reflow (TranslateBlue kettle-manual App Store fixture)."""
import unittest

from pdf2zh.converter import fold_cjk_compat, is_breakable_wide, is_cjk_text_mark


class TestCjkTextMarks(unittest.TestCase):
    def test_prolonged_sound_mark_is_text(self):
        # "スタート" / "プレート": ー is Unicode Lm; it used to become a {vN} formula glyph that the
        # translator split around ("Quick Star{v0}t Guide", "power supply pre {v1} from").
        for ch in "ー々ゝゞ゛゜\u3000ｰﾞﾟ":
            self.assertTrue(is_cjk_text_mark(ch), repr(ch))

    def test_latin_modifiers_stay_formula_candidates(self):
        for ch in "ʼˆ˜":
            self.assertFalse(is_cjk_text_mark(ch), repr(ch))


class TestFoldCjkCompat(unittest.TestCase):
    def test_kangxi_radicals_map_to_ideographs(self):
        self.assertEqual(fold_cjk_compat("満⽔まで⽔を⼊れて⼀度"), "満水まで水を入れて一度")

    def test_radical_supplement_forms(self):
        self.assertEqual(fold_cjk_compat("保温は最⻑ 2 時間"), "保温は最長 2 時間")

    def test_other_text_untouched(self):
        s = "70℃・80℃ ＭＩＮ MAX ①"
        self.assertEqual(fold_cjk_compat(s), s)


class TestBreakClasses(unittest.TestCase):
    def test_wide_and_narrow(self):
        self.assertTrue(is_breakable_wide("水"))
        self.assertTrue(is_breakable_wide("ア"))
        self.assertFalse(is_breakable_wide("a"))
        self.assertFalse(is_breakable_wide("-"))


if __name__ == "__main__":
    unittest.main()
