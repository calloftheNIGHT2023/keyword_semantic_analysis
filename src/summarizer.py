"""Extractive summarization based on semantic centrality."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .utils import EmbeddingBackend, cosine_similarity_matrix, split_sentences


def extractive_summary(text: str, top_n: int = 3) -> List[str]:
    """Select top-n sentences by similarity to the full document embedding."""

    sentences = split_sentences(text)
    if not sentences:
        return []
    if len(sentences) <= top_n:
        return sentences
    backend = EmbeddingBackend()
    embeddings = backend.encode([text] + sentences)
    scores = cosine_similarity_matrix(embeddings[1:], embeddings[0]).ravel()
    selected = sorted(np.argsort(scores)[::-1][:top_n].tolist())
    return [sentences[i] for i in selected]


def extractive_summary_with_evidence(text: str, top_n: int = 3) -> Dict:
    """Return extractive summary with parameters and sentence-level evidence."""

    sentences = split_sentences(text)
    if not sentences:
        return {
            "summary": [],
            "parameters": {"top_n": top_n, "selection_metric": "document_sentence_cosine"},
            "evidence": [],
        }
    backend = EmbeddingBackend()
    embeddings = backend.encode([text] + sentences)
    scores = cosine_similarity_matrix(embeddings[1:], embeddings[0]).ravel()
    selected = sorted(np.argsort(scores)[::-1][: min(top_n, len(sentences))].tolist())
    return {
        "summary": [sentences[i] for i in selected],
        "parameters": {
            "top_n": top_n,
            "selection_metric": "document_sentence_cosine",
            "embedding_backend": backend.backend_name,
        },
        "evidence": [
            {
                "sentence_index": i,
                "sentence": sentences[i],
                "score": float(scores[i]),
                "explanation": "Selected because it has high cosine similarity to the full document embedding.",
            }
            for i in selected
        ],
    }
