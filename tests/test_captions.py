"""Tests for captions.py: the label check (data rule 2) and attribute captions.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from captions import attribute_caption, contradicts_label, hindi_adjective, hinglish_caption

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/captions.yaml"))
WORDS = CFG["garment_words"]


def test_title_naming_own_garment_is_kept_even_if_it_mentions_others():
    assert not contradicts_label("women's cotton saree with blouse piece", "saree", WORDS)
    assert not contradicts_label("men white solid kurta with dhoti pants", "kurta_men", WORDS)


def test_title_naming_only_another_garment_is_dropped():
    assert contradicts_label("blue a line cotton striped kurti for women", "gowns", WORDS)        # real IndoFashion title
    assert contradicts_label("women's sana silk embroidered saree with blouse piece", "petticoats", WORDS)


def test_title_naming_no_garment_is_kept():
    assert not contradicts_label("women's printed cotton maroon", "dupattas", WORDS)


def test_whole_words_only():
    # "sari" must not match inside "safari"
    assert not contradicts_label("safari style cotton", "nehru_jackets", WORDS)


def test_attribute_caption_skips_unknown_and_uses_phrases():
    assert attribute_caption("saree", "maroon", "zari", "wedding", CFG) == "a maroon zari work saree for a wedding"
    assert attribute_caption("men kurta", "unknown", "plain", "casual", CFG) == "a plain men kurta for everyday wear"
    assert attribute_caption("dupatta", "orange", "unknown", "unknown", CFG) == "an orange dupatta"  # a/an


def test_attribute_caption_with_nothing_known_is_skipped():
    assert attribute_caption("gown", "unknown", "unknown", "unknown", CFG) is None


def test_hindi_adjective_gender():
    assert hindi_adjective("neela", feminine=False) == "neela"
    assert hindi_adjective("neela", feminine=True) == "neeli"
    assert hindi_adjective("gehra neela", feminine=True) == "gehri neeli"
    assert hindi_adjective("laal", feminine=True) == "laal"        # doesn't end in -a: unchanged


def test_hinglish_caption():
    assert hinglish_caption("lehenga", "red", "wedding", CFG) == "shaadi ke liye laal lehenga"
    assert hinglish_caption("women_kurta", "blue", "casual", CFG) == "roz pehenne ke liye neeli kurti"
    assert hinglish_caption("kurta_men", "blue", "unknown", CFG) == "neela gents kurta"
    assert hinglish_caption("saree", "maroon", "festive", CFG) == "tyohar ke liye maroon saree"   # no Hindi word: as-is
    assert hinglish_caption("gowns", "multicolour", "unknown", CFG) is None
