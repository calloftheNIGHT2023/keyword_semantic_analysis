"""TextRank keyword extraction using a token co-occurrence graph.

The implementation exposes graph-level evidence so the result is inspectable:
node degree, weighted degree, PageRank score, window size, and graph size.
"""

from __future__ import annotations

from collections import defaultdict
from typing import List

import networkx as nx

from .text_preprocess import preprocess_text


def build_cooccurrence_graph(tokens: List[str], window_size: int = 4) -> nx.Graph:
    """Build an undirected co-occurrence graph from ordered tokens."""

    graph = nx.Graph()
    for token in tokens:
        graph.add_node(token)
    for i, token in enumerate(tokens):
        # TextRank 的核心假设：在局部窗口内频繁共同出现的词，语义上更相关。
        # window_size 越大，图越稠密；越小，越强调局部搭配关系。
        neighbors = tokens[i + 1 : i + window_size]
        for neighbor in neighbors:
            if token == neighbor:
                continue
            # 重复共现累加到 edge weight，PageRank 会把它视为更强的语义连接。
            current = graph[token][neighbor]["weight"] if graph.has_edge(token, neighbor) else 0.0
            graph.add_edge(token, neighbor, weight=current + 1.0)
    return graph


def extract_textrank_keywords(text: str, top_k: int = 10, window_size: int = 4) -> List[dict]:
    """Extract top-k keywords with NetworkX PageRank over word co-occurrences.

    Args:
        text: Input document.
        top_k: Number of keywords to return.
        window_size: Co-occurrence window size over the token stream.

    Returns:
        A list of dictionaries with keyword, score, rank, parameters, and graph
        evidence for interpretation.
    """

    tokens = preprocess_text(text).tokens
    if not tokens:
        return []
    graph = build_cooccurrence_graph(tokens, window_size=window_size)
    if graph.number_of_nodes() == 0:
        return []
    try:
        # PageRank 将“与重要词相连”也视为重要性来源，适合无监督关键词抽取。
        ranks = nx.pagerank(graph, weight="weight")
    except Exception:
        # 极端小图或数值异常时退回词频，保证模块不会中断主流程。
        counts = defaultdict(float)
        for token in tokens:
            counts[token] += 1.0
        ranks = dict(counts)
    ordered = sorted(ranks.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        {
            "keyword": keyword,
            "score": float(score),
            "method": "textrank",
            "rank": rank,
            "parameters": {
                "top_k": top_k,
                "window_size": window_size,
                "pagerank_weight": "weight",
            },
            "evidence": {
                "pagerank": float(score),
                "node_degree": int(graph.degree(keyword)),
                "weighted_degree": float(graph.degree(keyword, weight="weight")),
                "graph_nodes": graph.number_of_nodes(),
                "graph_edges": graph.number_of_edges(),
            },
            "explanation": "TextRank score reflects centrality in the token co-occurrence graph.",
        }
        for rank, (keyword, score) in enumerate(ordered, start=1)
    ]
