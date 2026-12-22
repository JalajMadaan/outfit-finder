"""Ranking metrics for ONE query. evaluate.py averages them over all queries.

retrieved = product ids from search, best first.
relevant  = the set of correct ids for this query (binary relevance: right or wrong).

Which metric where (D-31): Precision@5, MRR, NDCG@10 on the test queries;
Recall@5 only when each query has one right answer (epoch selection, Flickr8k).
"""

import math


def hits_at_k(retrieved: list[str], relevant: set[str], k: int) -> int:
    """How many of the top k are relevant."""
    return sum(pid in relevant for pid in retrieved[:k])


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Share of the top k that is relevant: "how many of the 5 shown are right?"."""
    return hits_at_k(retrieved, relevant, k) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Share of ALL relevant items found in the top k. Capped at k / len(relevant)."""
    return hits_at_k(retrieved, relevant, k) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant item (1st -> 1, 2nd -> 0.5, ...), 0 if none.

    The mean of this over queries is MRR.
    """
    for rank, pid in enumerate(retrieved, start=1):
        if pid in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Rewards relevant items near the top. 1.0 = best possible order, 0 = no hits.

    DCG:  each hit at rank r is worth 1 / log2(r + 1), so rank 1 = 1, rank 3 = 0.5.
    IDCG: the DCG of a perfect list, with min(k, len(relevant)) hits at ranks 1, 2, 3...
    """
    dcg = sum(1 / math.log2(rank + 1)
              for rank, pid in enumerate(retrieved[:k], start=1) if pid in relevant)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / idcg
