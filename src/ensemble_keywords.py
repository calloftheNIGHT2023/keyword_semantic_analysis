"""Ensemble keyword ranking across TF-IDF, TextRank, and embedding methods.

The ensemble layer keeps method provenance and normalized component scores so
the final ranking can be audited instead of treated as a black box.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, List

from .keyword_embedding import extract_embedding_keywords
from .keyword_textrank import extract_textrank_keywords
from .keyword_tfidf import extract_tfidf_keywords
from .utils import minmax_normalize


def normalize_keyword_results(results: Iterable[dict]) -> List[dict]:
    """Normalize scores within one method's result list."""

    items = list(results)
    # 不同算法的原始分数不可直接比较：TF-IDF、PageRank、cosine 分布都不同。
    # 先在方法内部做 min-max，才能进行公平的跨方法融合。
    normalized = minmax_normalize([float(item.get("score", 0.0)) for item in items])
    output = []
    for item, score in zip(items, normalized):
        cloned = dict(item)
        cloned["score"] = float(score)
        output.append(cloned)
    return output


def merge_keyword_results(method_results: Iterable[Iterable[dict]], top_k: int = 10) -> List[dict]:
    """Merge normalized keyword lists and keep method provenance.

    Args:
        method_results: Keyword result lists from individual algorithms.
        top_k: Number of merged keywords to return.

    Returns:
        A ranked list with combined score, source methods, and per-method
        normalized contributions.
    """

    merged = defaultdict(lambda: {"score": 0.0, "sources": set(), "component_scores": {}})
    for results in method_results:
        for item in normalize_keyword_results(results):
            keyword = str(item["keyword"]).strip()
            if not keyword:
                continue
            method = str(item.get("method", "unknown"))
            score = float(item["score"])
            # 同一个关键词可能被多个算法命中。这里累加归一化分数，同时保留
            # component_scores，后续可以解释“哪些算法支持了这个关键词”。
            merged[keyword]["score"] += score
            merged[keyword]["sources"].add(method)
            merged[keyword]["component_scores"][method] = score

    ranked = sorted(merged.items(), key=lambda kv: kv[1]["score"], reverse=True)[:top_k]
    return [
        {
            "keyword": keyword,
            "score": float(payload["score"] / max(len(payload["sources"]), 1)),
            "method": "ensemble",
            "rank": rank,
            "sources": sorted(payload["sources"]),
            "parameters": {
                "top_k": top_k,
                "normalization": "per-method min-max",
                "merge_strategy": "average normalized score over contributing methods",
            },
            "evidence": {
                "component_scores": dict(sorted(payload["component_scores"].items())),
                "source_count": len(payload["sources"]),
                "raw_sum": float(payload["score"]),
            },
            "explanation": "Ensemble score averages normalized scores from the methods that selected the keyword.",
        }
        for rank, (keyword, payload) in enumerate(ranked, start=1)
    ]


def extract_ensemble_keywords(text: str, top_k: int = 10) -> List[dict]:
    """Run all extractors and return a normalized ensemble keyword ranking."""

    return merge_keyword_results(
        [
            extract_tfidf_keywords(text, top_k=top_k * 2),
            extract_textrank_keywords(text, top_k=top_k * 2),
            extract_embedding_keywords(text, top_k=top_k * 2),
        ],
        top_k=top_k,
    )
