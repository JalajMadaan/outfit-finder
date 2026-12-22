"""Build data/demo_queries.json: the 10 demo queries with model A's pass/fail.

Pass rule (CLAUDE.md §5): top-1 relevant AND at least 3 of the top 5 relevant.
Computed here from the labels, so the UI badges are never judged by eye.

Run: python src/make_demo_queries.py --config configs/demo.yaml
"""

import argparse
import json
from pathlib import Path

import yaml

from evaluate import score_query
from search_service import search_texts

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/demo.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config))

    by_text = {q["query"]: q for q in map(json.loads, open(ROOT / cfg["queries_file"]))}
    demo = [{**by_text[d["query"]], **d} for d in cfg["demo"]]   # KeyError = not a test query
    results = search_texts([d["query"] for d in demo], model=cfg["model"], k=10)

    out = []
    for d, hits in zip(demo, results):
        s = score_query([r["id"] for r in hits], set(d["relevant"]))
        out.append({"qid": d["qid"], "query": d["query"], "type": d["type"], "lang": d["lang"],
                    "wear": d["wear"], "why": d["why"],
                    f"model_{cfg['model']}_pass": bool(s["demo_pass"]),
                    f"model_{cfg['model']}_precision@5": s["precision@5"]})
        print(f"{'PASS' if s['demo_pass'] else 'fail'}  P@5={s['precision@5']:.1f}  {d['query']}")

    n_pass = sum(o[f"model_{cfg['model']}_pass"] for o in out)
    assert n_pass == 5, f"expected 5 pass / 5 fail, got {n_pass} pass"
    json.dump(out, open(ROOT / cfg["out_file"], "w"), indent=2, ensure_ascii=False)
    print(f"-> {cfg['out_file']} ({n_pass} pass, {len(out) - n_pass} fail)")


if __name__ == "__main__":
    main()
