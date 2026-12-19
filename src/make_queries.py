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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/queries.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))

    products = pd.read_csv(cfg["products_csv"])
    test = products[products["split"] == "test"]

    queries = category_queries(test, cfg["category"])
    texts = [q["query"] for q in queries]
    assert len(texts) == len(set(texts)), "duplicate query text"
    assert set(cfg["category"]) == set(test["class"]), "every class needs queries"

    with open(cfg["out_jsonl"], "w") as f:
        for qid, q in enumerate(queries, start=1):
            f.write(json.dumps({"qid": qid, **q}) + "\n")

    sizes = pd.Series([len(q["relevant"]) for q in queries])
    print(f"wrote {len(queries)} queries to {cfg['out_jsonl']}")
    print(pd.Series([q["type"] for q in queries]).value_counts().to_string())
    print(f"relevant per query: min {sizes.min()}, max {sizes.max()}")


if __name__ == "__main__":
    main()
