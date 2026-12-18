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


def test_synonyms_are_mapped_before_checking_lists():
    raw = '{"colour": "Multi-Color", "fabric": "polyester", "work": "zari work", "occasion": "festival"}'
    assert parse_answer(raw, CHOICES, CFG["synonyms"]) == {
        "colour": "multicolour", "fabric": "synthetic", "work": "zari", "occasion": "festive"}
    assert parse_answer(raw, CHOICES)["occasion"] == "unknown"  # without synonyms, trial-1 behaviour


def test_every_synonym_points_to_a_real_choice():
    all_choices = {v for values in CHOICES.values() for v in values}
    assert set(CFG["synonyms"].values()) <= all_choices  # a typo in the config would silently do nothing


def test_prompt_has_garment_and_lists():
    prompt = build_prompt(CFG["prompt"], "men kurta", CHOICES)
    assert "men kurta" in prompt
    assert "- fabric: silk, cotton" in prompt
    assert '{"colour": "...", "fabric": "...", "work": "...", "occasion": "..."}' in prompt  # braces survive .format
