"""Build data/test_queries.jsonl: search queries + the test ids that count as correct answers.

Why: retrieval is scored per query ("did the right products come back in the top 5?").
Each line: {"qid", "query", "type", "lang", "relevant": [test ids]}.

Category queries: relevant = all test images of the class (human labels).
Colour/occasion/work queries (from Qwen test labels) and Hinglish queries are added later.

Run: python src/make_queries.py --config configs/queries.yaml
"""

import argparse
import json

import pandas as pd
import yaml


def category_queries(test: pd.DataFrame, phrasings: dict[str, list[str]]) -> list[dict]:
    """One query per phrasing; every test image of that class is relevant."""
    queries = []
    for label, texts in phrasings.items():
        relevant = sorted(test.loc[test["class"] == label, "id"])
        for text in texts:
            queries.append({"query": text, "type": "category", "lang": "en", "class": label, "relevant": relevant})
    return queries


def noun_only(template: str) -> str:
    """"men's {x} kurta" -> "men's kurta" (for occasion queries, which have no colour word)."""
    return " ".join(template.replace("{x}", "").split())


def attribute_queries(test: pd.DataFrame, cfg: dict) -> list[dict]:
    """Colour / work / occasion queries, chosen by simple counting rules so the choice is repeatable.

    Relevant = images of the class whose Qwen label matches. Only combinations with
    at least `min_relevant` images are kept (too few relevant images = noisy score).
    """
    queries, min_rel = [], cfg["min_relevant"]
    work_group = test["work"].map(cfg["work"]["groups"]).fillna("unknown")

    for label, template in cfg["noun"].items():
        in_class = test["class"] == label
        n_class = in_class.sum()

        colours = test.loc[in_class, "colour"].value_counts()
        colours = colours[~colours.index.isin(cfg["colour"]["skip"]) & (colours >= min_rel)]
        for colour in colours.index[: cfg["colour"]["per_class"]]:
            rel = test.loc[in_class & (test["colour"] == colour), "id"]
            queries.append({"query": template.format(x=colour), "type": "colour", "lang": "en",
                            "class": label, "colour": colour, "relevant": sorted(rel)})

        groups = work_group[in_class].value_counts()
        groups = groups[(groups.index != "unknown") & (groups >= min_rel)
                        & (groups / n_class <= cfg["work"]["max_share"])]
        for group in groups.index[: cfg["work"]["per_class"]]:
            rel = test.loc[in_class & (work_group == group), "id"]
            queries.append({"query": template.format(x=group), "type": "craft_occasion", "lang": "en",
                            "class": label, "work": group, "relevant": sorted(rel)})

        occasions = test.loc[in_class, "occasion"].value_counts()
        occasions = occasions[(occasions.index != "unknown") & (occasions >= min_rel)
                              & (occasions / n_class <= cfg["occasion"]["max_share"])]
        for occasion in occasions.index[: cfg["occasion"]["per_class"]]:
            rel = test.loc[in_class & (test["occasion"] == occasion), "id"]
            text = cfg["occasion"]["phrases"][occasion].format(noun=noun_only(template))
            queries.append({"query": text, "type": "craft_occasion", "lang": "en",
                            "class": label, "occasion": occasion, "relevant": sorted(rel)})
    return queries


def hinglish_queries(test: pd.DataFrame, specs: list[dict], min_rel: int) -> list[dict]:
    """Hand-written Hinglish queries; relevance = class + any colour/occasion given.

    Type follows the filters: colour -> "colour", occasion -> "craft_occasion", else "category".
    Queries with too few relevant images are skipped (and reported) rather than silently kept.
    """
    queries = []
    for spec in specs:
        mask = test["class"] == spec["class"]
        for key in ("colour", "occasion"):
            if key in spec:
                mask &= test[key] == spec[key]
        rel = sorted(test.loc[mask, "id"])
        if len(rel) < min_rel:
            print(f"  skipped Hinglish query (only {len(rel)} relevant): {spec['query']}")
            continue
        qtype = "colour" if "colour" in spec else "craft_occasion" if "occasion" in spec else "category"
        queries.append({**spec, "type": qtype, "lang": "hinglish", "relevant": rel})
    return queries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/queries.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))

    products = pd.read_csv(cfg["products_csv"])
    test = products[products["split"] == "test"]
    attrs = pd.read_csv(cfg["attributes_csv"])[["id", "colour", "work", "occasion"]]
    test = test.merge(attrs, on="id", how="left")
    assert test["colour"].notna().all(), "every test image needs Qwen labels"

    queries = (category_queries(test, cfg["category"]) + attribute_queries(test, cfg)
               + hinglish_queries(test, cfg["hinglish"], cfg["hinglish_min_relevant"]))
    texts = [q["query"] for q in queries]
    assert len(texts) == len(set(texts)), "duplicate query text"
    assert set(cfg["category"]) == set(test["class"]), "every class needs queries"

    with open(cfg["out_jsonl"], "w") as f:
        for qid, q in enumerate(queries, start=1):
            f.write(json.dumps({"qid": qid, **q}) + "\n")

    sizes = pd.Series([len(q["relevant"]) for q in queries])
    print(f"wrote {len(queries)} queries to {cfg['out_jsonl']}")
    print(pd.DataFrame(queries).groupby(["lang", "type"]).size().to_string())
    print(f"relevant per query: min {sizes.min()}, max {sizes.max()}")


if __name__ == "__main__":
    main()
