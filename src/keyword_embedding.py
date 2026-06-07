"""Embedding-based keyword extraction with optional MMR de-duplication.

The extractor reports semantic similarity, candidate-generation settings, MMR
configuration, and the embedding backend. This keeps the module usable both as
an application component and as an inspectable research baseline.
"""

from __future__ import annotations

from collections import Counter
from typing import List

import numpy as np

from .text_preprocess import preprocess_text
from .utils import EmbeddingBackend, cosine_similarity_matrix, unique_preserve_order


def generate_candidate_keywords(text: str, max_candidates: int = 80) -> List[str]:
    """Generate candidate unigrams and short bigrams from preprocessed tokens."""

    tokens = preprocess_text(text).tokens
    if not tokens:
        return []
    counts = Counter(tokens)
    # 候选词先不直接交给 embedding 模型全量穷举，而是用词频筛一批高召回候选。
    # 这是 KeyBERT 类方法常见的两阶段思路：候选生成 + 语义重排序。
    unigram_candidates = [w for w, _ in counts.most_common(max_candidates)]
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1) if tokens[i] != tokens[i + 1]]
    bigram_candidates = [w for w, _ in Counter(bigrams).most_common(max_candidates // 2)]
    return unique_preserve_order(unigram_candidates + bigram_candidates)[:max_candidates]


def mmr_select(
    candidates: List[str],
    candidate_scores: np.ndarray,
    candidate_embeddings: np.ndarray,
    top_k: int,
    diversity: float = 0.35,
) -> List[int]:
    """Select candidate indices with Maximal Marginal Relevance."""

    if not candidates:
        return []
    selected = [int(np.argmax(candidate_scores))]
    remaining = set(range(len(candidates))) - set(selected)
    while remaining and len(selected) < top_k:
        best_idx = None
        best_score = -float("inf")
        selected_emb = candidate_embeddings[selected]
        for idx in remaining:
            relevance = float(candidate_scores[idx])
            redundancy = float(np.max(cosine_similarity_matrix(candidate_embeddings[idx], selected_emb)))
            # MMR = relevance - redundancy。diversity 越大，越惩罚与已选关键词相似的候选，
            # 因而结果更分散；diversity 越小，越接近纯语义相似度 top-k。
            mmr_score = (1 - diversity) * relevance - diversity * redundancy
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


def extract_embedding_keywords(
    text: str,
    top_k: int = 10,
    use_mmr: bool = True,
    diversity: float = 0.35,
    max_candidates: int = 80,
) -> List[dict]:
    """Extract semantic keywords by comparing candidates with the document vector.

    Args:
        text: Input document.
        top_k: Number of keywords to return.
        use_mmr: Whether to apply Maximal Marginal Relevance.
        diversity: MMR diversity penalty. Larger values reduce redundancy.
        max_candidates: Maximum number of unigram/bigram candidates.

    Returns:
        A list of dictionaries with keyword, semantic score, rank, parameters,
        and evidence for interpretation.
    """

    candidates = generate_candidate_keywords(text, max_candidates=max_candidates)
    if not candidates:
        return []
    # 第一个向量是全文，后面的向量是候选关键词。放在同一次 encode 中可以让
    # fallback TF-IDF 使用同一个词表，避免不同批次向量维度不一致。
    backend = EmbeddingBackend()
    embeddings = backend.encode([text] + candidates)
    doc_embedding = embeddings[0:1]
    candidate_embeddings = embeddings[1:]
    # 语义相关性分数：候选关键词越接近全文 embedding，越可能代表主题。
    scores = cosine_similarity_matrix(candidate_embeddings, doc_embedding).ravel()
    if use_mmr:
        order = mmr_select(candidates, scores, candidate_embeddings, top_k=top_k, diversity=diversity)
    else:
        order = list(np.argsort(scores)[::-1][:top_k])
    return [
        {
            "keyword": candidates[i],
            "score": float(scores[i]),
            "method": "embedding",
            "rank": rank,
            "parameters": {
                "top_k": top_k,
                "use_mmr": use_mmr,
                "diversity": diversity,
                "max_candidates": max_candidates,
            },
            "evidence": {
                "document_candidate_cosine": float(scores[i]),
                "candidate_count": len(candidates),
                "embedding_backend": backend.backend_name,
                "selection_strategy": "mmr" if use_mmr else "cosine_topk",
            },
            "explanation": "Embedding score is cosine similarity between the document vector and candidate keyword vector.",
        }
        for rank, i in enumerate(order, start=1)
    ]
