"""Sentence-level semantic analysis for Chinese and English text.

This module is intentionally verbose in its returned metadata. The output can
be used in a research write-up to explain sentence representation, centrality,
keyword grounding, and similarity-threshold clustering.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .keyword_tfidf import extract_tfidf_keywords
from .utils import EmbeddingBackend, cosine_similarity_matrix, split_sentences


def cluster_sentences(similarity_matrix: np.ndarray, threshold: float = 0.42) -> List[List[int]]:
    """Cluster sentences with a deterministic similarity-threshold graph.

    Two sentences are connected when their cosine similarity is above the
    threshold. Connected components become topic clusters.
    """

    n = similarity_matrix.shape[0]
    visited = set()
    clusters: List[List[int]] = []
    for start in range(n):
        if start in visited:
            continue
        stack = [start]
        cluster = []
        visited.add(start)
        while stack:
            idx = stack.pop()
            cluster.append(idx)
            # 这是一个简单但可解释的图聚类：相似度超过阈值就连边，
            # DFS 找到的连通分量就是一个主题簇。
            neighbors = [j for j in range(n) if j not in visited and similarity_matrix[idx, j] >= threshold]
            for neighbor in neighbors:
                visited.add(neighbor)
                stack.append(neighbor)
        clusters.append(sorted(cluster))
    return clusters


def analyze_text_semantics(text: str, keywords: List[str] | None = None, cluster_threshold: float = 0.42) -> Dict:
    """Compute document, sentence, similarity, core sentence, and topic clusters.

    Args:
        text: Input document.
        keywords: Optional keyword list for sentence grounding.
        cluster_threshold: Similarity threshold used for sentence clustering.

    Returns:
        A dictionary containing embeddings, similarity matrix, representative
        sentences, keyword grounding results, topic clusters, parameters, and
        interpretation notes.
    """

    sentences = split_sentences(text)
    if not sentences:
        return {
            "sentences": [],
            "document_embedding": [],
            "sentence_embeddings": [],
            "similarity_matrix": [],
            "core_sentence": "",
            "keyword_related_sentences": {},
            "clusters": [],
            "embedding_backend": "none",
            "parameters": {"cluster_threshold": cluster_threshold},
        }

    backend = EmbeddingBackend()
    # 一次性编码全文和句子，使所有句子 embedding 位于同一个向量空间。
    embeddings = backend.encode([text] + sentences)
    document_embedding = embeddings[0]
    sentence_embeddings = embeddings[1:]
    # 与全文最相似的句子可视为语义中心句，这比简单取第一句更适合研究展示。
    sentence_doc_scores = cosine_similarity_matrix(sentence_embeddings, document_embedding).ravel()
    similarity_matrix = cosine_similarity_matrix(sentence_embeddings)
    core_idx = int(np.argmax(sentence_doc_scores))

    keyword_related_sentences = {}
    if keywords:
        combined_embeddings = backend.encode(list(keywords) + sentences)
        kw_embeddings = combined_embeddings[: len(keywords)]
        comparable_sentence_embeddings = combined_embeddings[len(keywords) :]
        kw_sentence_scores = cosine_similarity_matrix(kw_embeddings, comparable_sentence_embeddings)
        for kw, row in zip(keywords, kw_sentence_scores):
            idx = int(np.argmax(row))
            keyword_related_sentences[kw] = {
                "sentence_index": idx,
                "sentence": sentences[idx],
                "score": float(row[idx]),
                "explanation": "This sentence has the highest cosine similarity to the keyword embedding.",
            }

    clusters = []
    for cluster_ids in cluster_sentences(similarity_matrix, threshold=cluster_threshold):
        # 每个簇的代表句选择“簇内最接近全文主题”的句子，而不是随机挑选。
        representative = max(cluster_ids, key=lambda i: sentence_doc_scores[i])
        cluster_text = " ".join(sentences[i] for i in cluster_ids)
        cluster_keywords = [item["keyword"] for item in extract_tfidf_keywords(cluster_text, top_k=5)]
        clusters.append(
            {
                "sentence_indices": cluster_ids,
                "representative_sentence": sentences[representative],
                "representative_score": float(sentence_doc_scores[representative]),
                "keywords": cluster_keywords,
                "sentences": [sentences[i] for i in cluster_ids],
                "explanation": "Cluster is a connected component in the sentence similarity graph.",
            }
        )

    return {
        "sentences": sentences,
        "document_embedding": document_embedding.tolist(),
        "sentence_embeddings": sentence_embeddings.tolist(),
        "similarity_matrix": similarity_matrix.tolist(),
        "core_sentence": sentences[core_idx],
        "core_sentence_index": core_idx,
        "core_sentence_score": float(sentence_doc_scores[core_idx]),
        "sentence_document_scores": sentence_doc_scores.tolist(),
        "keyword_related_sentences": keyword_related_sentences,
        "clusters": clusters,
        "embedding_backend": backend.backend_name,
        "parameters": {
            "cluster_threshold": cluster_threshold,
            "sentence_similarity_metric": "cosine",
            "core_sentence_metric": "document_sentence_cosine",
            "keyword_sentence_metric": "keyword_sentence_cosine",
        },
        "explanation": {
            "core_sentence": "The core sentence is the sentence most similar to the full document embedding.",
            "similarity_matrix": "Rows and columns are sentence embeddings compared by cosine similarity.",
            "topic_clusters": "Topic groups are produced by thresholding sentence similarities and taking connected components.",
        },
    }
