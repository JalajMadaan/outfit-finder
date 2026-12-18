"""Tests for the parts of attributes.py that don't need the model.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attributes import build_prompt, parse_answer

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/attributes.yaml"))
CHOICES = CFG["choices"]


def test_clean_json_answer():
    raw = '{"colour": "maroon", "fabric": "silk", "work": "zari", "occasion": "wedding"}'
    assert parse_answer(raw, CHOICES) == {"colour": "maroon", "fabric": "silk", "work": "zari", "occasion": "wedding"}


def test_extra_words_case_and_invented_values():
    raw = 'Sure! Here it is:\n```json\n{"colour": "Crimson", "fabric": "Silk", "work": "zari", "occasion": "Wedding"}\n```'
    # "crimson" is not in the list -> unknown; case is normalised
    assert parse_answer(raw, CHOICES) == {"colour": "unknown", "fabric": "silk", "work": "zari", "occasion": "wedding"}


def test_broken_answer_gives_all_unknown():
    assert parse_answer("I can't see the image", CHOICES) == {k: "unknown" for k in ["colour", "fabric", "work", "occasion"]}
    assert parse_answer('{"colour": "red", ', CHOICES)["colour"] == "unknown"  # cut-off JSON


def test_prompt_has_garment_and_lists():
    prompt = build_prompt(CFG["prompt"], "men kurta", CHOICES)
    assert "men kurta" in prompt
    assert "- fabric: silk, cotton" in prompt
    assert '{"colour": "...", "fabric": "...", "work": "...", "occasion": "..."}' in prompt  # braces survive .format
