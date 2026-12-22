"""Build indexes/catalogue_test.csv: what the app shows for each search result.

Why: the deployed app (Streamlit Cloud) only has what is in GitHub. products.csv
is git-ignored, and images can't be in a public repo (IndoFashion licence).
So the app gets a small text table: id, class, cleaned title, and the shop's
own image link (we host no images).

Image links are upgraded to a sharper size where the shop allows it:
Amazon _UL320_ -> _UL640_ (437x640), Flipkart /image/309/371/ -> /image/640/640/.

Run: python src/make_catalogue.py --config configs/embed.yaml
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sharper_url(url: str) -> str:
    """Ask the shop's image server for a bigger version of the same picture.

    Some rows say "N/A" instead of a link -> "" (the app shows a placeholder).
    """
    if not url.startswith("http"):
        return ""
    url = url.replace("._AC_UL320_.", "._AC_UL640_.")                   # Amazon
    return re.sub(r"(flixcart\.com/image/)\d+/\d+/", r"\g<1>640/640/", url)  # Flipkart


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/embed.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config))
    data_cfg = yaml.safe_load(open(ROOT / cfg["data_config"]))
    split = cfg["split"]

    # image_url is only in the raw JSON; build the same ids as prepare_data.py
    raw = Path(data_cfg["dataset_root"]).expanduser() / f"{split}_data.json"
    urls = {f"{split}_{Path(r['image_path']).stem}": r.get("image_url") or ""
            for r in map(json.loads, open(raw))}

    products = pd.read_csv(ROOT / data_cfg["products"]["out_csv"])
    cat = products[products["split"] == split][["id", "class", "title_clean"]].rename(
        columns={"title_clean": "title"})
    cat["title"] = cat["title"].fillna("")
    cat["image_url"] = cat["id"].map(urls).fillna("").map(sharper_url)

    ids = json.load(open(ROOT / cfg["out_dir"] / "model_a_ids.json"))
    assert set(ids) == set(cat["id"]), "catalogue must cover exactly the indexed products"

    out = ROOT / cfg["catalogue"]
    cat.to_csv(out, index=False)
    print(f"{len(cat)} products -> {out}  (no image link: {(cat['image_url'] == '').sum()})")


if __name__ == "__main__":
    main()
