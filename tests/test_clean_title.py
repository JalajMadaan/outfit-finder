"""Tests for clean_title, using real IndoFashion titles.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # so we can import src/prepare_data.py

from prepare_data import clean_title


def test_removes_code_and_size_keeps_colour():
    # glued text: punctuation must split it before the code is dropped, or "kurti" and "blue" are lost too
    assert clean_title("Cotton Printed Kurti(VCK1293_Blue_Free Size)") == "cotton printed kurti blue"
    assert clean_title("Women's South Cotton Printed Blouse (Orange)", "RENE") == "women's south cotton printed blouse orange"


def test_removes_pack_and_html():
    raw = "Women's Regular Fit Ethnic Wear Palazzo Trousers (Multicolour, Free Size) - Pack of 2"
    assert clean_title(raw) == "women's regular fit ethnic wear palazzo trousers multicolour"
    assert clean_title("Peach-Coloured &amp; Beige Lehenga") == "peach coloured and beige lehenga"


def test_removes_brand_as_whole_word_only():
    assert clean_title("LACIRA Solid Women Dhoti", "LACIRA") == "solid women dhoti"
    assert clean_title("Serene Silk Saree", "RENE") == "serene silk saree"  # "rene" inside "serene" stays


def test_generic_brand_and_missing_title():
    assert clean_title("Generic Women Saree", "Generic") == "generic women saree"  # "Generic" is not a real brand
    assert clean_title(float("nan")) == ""
    assert clean_title("N/A") == ""  # IndoFashion writes missing titles as the text "N/A"
    assert clean_title("See Designs") == ""
