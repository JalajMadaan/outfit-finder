"""Build data/captions.csv: the texts paired with each image for contrastive training.

Why several captions per image: CLIP learns from (image, text) pairs. More varied,
correct text per image teaches more words (garment, colour, decoration, occasion).
Each epoch, training picks one caption per image at random.

Sources (column `source`):
  template - "a photo of a saree": every product, so no image is left without text
  title    - the cleaned seller title, only if it doesn't name a different garment (data rule 2)
  vlm      - "a maroon zari work saree for a wedding", from Qwen attributes (if labelled)
  hinglish - "shaadi ke liye laal saree", template-based from the same attributes

Only train (minus leaks) and val get captions; test never does.

Run: python src/captions.py --config configs/captions.yaml
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml


def mentions(title: str, words: list[str]) -> bool:
    """True if the title contains any of the words as a whole word."""
    return bool(re.search(r"\b(" + "|".join(map(re.escape, words)) + r")\b", title))


def contradicts_label(title: str, label: str, garment_words: dict[str, list[str]]) -> bool:
    """Data rule 2: the title names another garment and not its own.

    "saree with blouse piece" on a saree -> fine (names its own garment).
    "cotton kurti" on a gown -> contradicts (names kurti, not gown).
    "women's printed cotton" -> fine (names no garment at all).
    """
    if mentions(title, garment_words[label]):
        return False
    own = set(garment_words[label])
    others = {w for cls, words in garment_words.items() if cls != label for w in words} - own
    return mentions(title, sorted(others))


def attribute_caption(garment: str, colour: str, work: str, occasion: str, cfg: dict) -> str | None:
    """'a maroon zari work saree for a wedding'; unknown parts are left out."""
    parts = [p for p in (
        colour if colour != "unknown" else None,
        cfg["work_phrases"].get(work),
        garment,
        cfg["occasion_phrases"].get(occasion),
    ) if p]
    if len(parts) == 1:  # only the garment: adds nothing over the templates
        return None
    text = " ".join(parts)
    article = "an" if text[0] in "aeiou" else "a"
    return f"{article} {text}"


def hindi_adjective(word: str, feminine: bool) -> str:
    """Hindi adjectives ending in -a take -i before a feminine noun: neela kurta / neeli kurti.

    Applied to every word, so "gehra neela" -> "gehri neeli". Words not ending in -a stay (laal, gulabi, safed).
    """
    if not feminine:
        return word
    return " ".join(w[:-1] + "i" if w.endswith("a") else w for w in word.split())


def hinglish_caption(label: str, colour: str, occasion: str, cfg: dict) -> str | None:
    """'shaadi ke liye laal lehenga'; None if neither colour nor occasion is known."""
    colour_word = None if colour in ("unknown", "multicolour") else cfg["hinglish_colour"].get(colour, colour)
    if colour_word:
        colour_word = hindi_adjective(colour_word, label in cfg["feminine_classes"])
    occasion_word = cfg["hinglish_occasion"].get(occasion)
    if not (colour_word or occasion_word):
        return None
    return " ".join(p for p in (occasion_word, colour_word, cfg["hinglish_garment"][label]) if p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/captions.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    class_names = yaml.safe_load(open(cfg["class_names_from"]))["class_names"]

    products = pd.read_csv(cfg["products_csv"], keep_default_na=False)
    leaks = set(pd.read_csv(cfg["leaks_csv"])["train_id"])
    products = products[products["split"].isin(cfg["splits"]) & ~products["id"].isin(leaks)]
    products = products.rename(columns={"class": "label"})  # "class" is a Python keyword: p.class won't work

    attr_files = [Path(f) for f in cfg["attributes_csvs"] if Path(f).exists()]
    attrs = pd.concat([pd.read_csv(f) for f in attr_files]).set_index("id") if attr_files else pd.DataFrame()

    rows, dropped = [], []
    for p in products.itertuples():
        garment = class_names[p.label]
        for t in cfg["templates"]:
            rows.append((p.id, p.split, t.format(garment=garment), "template"))
        if p.title_clean:
            if contradicts_label(p.title_clean, p.label, cfg["garment_words"]):
                dropped.append((p.id, p.label, p.title_clean))
            else:
                rows.append((p.id, p.split, p.title_clean, "title"))
        if p.id in attrs.index:
            a = attrs.loc[p.id]
            cap = attribute_caption(garment, a["colour"], a["work"], a["occasion"], cfg)
            if cap:
                rows.append((p.id, p.split, cap, "vlm"))
            hi = hinglish_caption(p.label, a["colour"], a["occasion"], cfg)
            if hi:
                rows.append((p.id, p.split, hi, "hinglish"))

    captions = pd.DataFrame(rows, columns=["id", "split", "caption", "source"])
    captions.to_csv(cfg["out_csv"], index=False)

    print(f"{products['id'].nunique()} products ({len(leaks)} leaked train ids excluded), "
          f"attribute files used: {[f.name for f in attr_files] or 'none'}")
    print(f"wrote {len(captions)} captions to {cfg['out_csv']}")
    print(captions.groupby(["split", "source"]).size().unstack(fill_value=0).to_string())
    print(f"titles dropped by the label check (rule 2): {len(dropped)}")
    d = pd.DataFrame(dropped, columns=["id", "class", "title"])
    print(d["class"].value_counts().to_string())
    print(d.sample(min(8, len(d)), random_state=42).to_string(index=False))


if __name__ == "__main__":
    main()
