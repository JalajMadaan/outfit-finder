"""Score each model on all test queries -> results/results.csv.

For every query: search -> top 10 ids -> Precision@5, MRR@10, NDCG@10, demo pass.
Then average: overall, per query type, and Hinglish only.

Demo pass rule (CLAUDE.md §5): top-1 is relevant AND at least 3 of the top 5 are.
Computed from labels, never judged by eye.

Run: python src/evaluate.py --config configs/evaluate.yaml
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from metrics import hits_at_k, ndcg_at_k, precision_at_k, reciprocal_rank
from search_service import search_texts

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["precision@5", "mrr@10", "ndcg@10", "demo_pass"]


def score_query(retrieved: list[str], relevant: set[str]) -> dict:
    """All metrics for one query."""
    return {
        "precision@5": precision_at_k(retrieved, relevant, 5),
        "mrr@10": reciprocal_rank(retrieved, relevant),   # retrieved holds the top 10
        "ndcg@10": ndcg_at_k(retrieved, relevant, 10),
        "demo_pass": retrieved[0] in relevant and hits_at_k(retrieved, relevant, 5) >= 3,
    }


def evaluate_model(model: str, queries: list[dict], k: int) -> pd.DataFrame:
    """One row per query: query info + its scores + the top-5 ids (for error analysis)."""
    results = search_texts([q["query"] for q in queries], model=model, k=k)
    rows = []
    for q, hits in zip(queries, results):
        retrieved = [r["id"] for r in hits]
        rows.append({"qid": q["qid"], "query": q["query"], "type": q["type"], "lang": q["lang"],
                     "n_relevant": len(q["relevant"]), **score_query(retrieved, set(q["relevant"])),
                     "top5": " ".join(retrieved[:5])})
    return pd.DataFrame(rows)


def summarise(per_query: pd.DataFrame, model: str) -> pd.DataFrame:
    """Average the metrics over groups of queries: all, each type, Hinglish only."""
    groups = {"all": per_query}
    groups.update({t: g for t, g in per_query.groupby("type")})
    groups["hinglish"] = per_query[per_query["lang"] == "hinglish"]
    return pd.DataFrame([{"model": model, "group": name, "n_queries": len(g),
                          **g[METRICS].mean().round(3).to_dict()} for name, g in groups.items()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evaluate.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config))

    queries = [json.loads(line) for line in open(ROOT / cfg["queries"])]
    out = ROOT / cfg["out_dir"]
    out.mkdir(exist_ok=True)

    summaries = []
    for model in cfg["models"]:
        per_query = evaluate_model(model, queries, cfg["k"])
        per_query.to_csv(out / f"per_query_{model}.csv", index=False)
        summaries.append(summarise(per_query, model))

    table = pd.concat(summaries)
    table.to_csv(out / "results.csv", index=False)
    print(table.to_string(index=False))
    print(f"\n-> {out}/results.csv (+ per_query_<model>.csv)")


if __name__ == "__main__":
    main()
