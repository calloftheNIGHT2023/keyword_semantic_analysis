"""Shared utilities for vectors, scoring, file parsing, and display."""

from __future__ import annotations

import io
import re
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Compute a stable cosine similarity matrix."""

    a = np.asarray(a, dtype=float)
    b = a if b is None else np.asarray(b, dtype=float)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    # 零向量通常来自空文本或极短文本。把范数置为 1 可以避免除零，
    # 同时让这些样本与其他向量的相似度自然保持为 0。
    a_norm[a_norm == 0] = 1.0
    b_norm[b_norm == 0] = 1.0
    return (a / a_norm) @ (b / b_norm).T


def minmax_normalize(scores: Sequence[float]) -> List[float]:
    """Normalize scores to [0, 1], preserving equal scores as 1.0."""

    if not scores:
        return []
    arr = np.asarray(scores, dtype=float)
    mn, mx = float(np.min(arr)), float(np.max(arr))
    if np.isclose(mx, mn):
        return [1.0 for _ in scores]
    return ((arr - mn) / (mx - mn)).tolist()


def split_sentences(text: str) -> List[str]:
    """Split Chinese or English text into sentences with punctuation heuristics."""

    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[。！？!?；;])\s*|(?<=[.])\s+", text)
    return [s.strip() for s in parts if s and s.strip()]


class EmbeddingBackend:
    """Sentence embedding backend with graceful offline fallback.

    It tries to load a locally cached sentence-transformers model. If
    unavailable, it falls back to a local TF-IDF character/word n-gram
    representation, avoiding surprise network downloads during tests.
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self.model_name = model_name
        self.model = None
        self.backend_name = "tfidf-fallback"
        try:
            from sentence_transformers import SentenceTransformer

            # 研究原型经常在无网络环境复现。local_files_only=True 避免测试时
            # 隐式下载模型；如果本地没有缓存，后面会退回到 TF-IDF 向量。
            self.model = SentenceTransformer(model_name, local_files_only=True)
            self.backend_name = "sentence-transformers"
        except Exception:
            self.model = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into numeric vectors."""

        safe_texts = [t if t else " " for t in texts]
        if self.model is not None:
            try:
                # normalize_embeddings=True 让点积等价于余弦相似度，便于解释。
                return np.asarray(self.model.encode(safe_texts, normalize_embeddings=True), dtype=float)
            except Exception:
                self.model = None
                self.backend_name = "tfidf-fallback"

        # fallback 采用 char_wb n-gram：对中文不依赖空格分词，对英文也能保留
        # 局部词形信息，是一个轻量、稳定、可复现的语义近似方案。
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
        matrix = vectorizer.fit_transform(safe_texts)
        return matrix.toarray().astype(float)


def read_uploaded_text(file_obj: io.BytesIO, filename: str, csv_text_column: str | None = None) -> str:
    """Read text from txt or csv-like uploaded files."""

    name = filename.lower()
    if name.endswith(".txt"):
        return file_obj.read().decode("utf-8", errors="ignore")
    if name.endswith(".csv"):
        df = pd.read_csv(file_obj)
        if csv_text_column and csv_text_column in df.columns:
            return "\n".join(df[csv_text_column].dropna().astype(str).tolist())
        text_cols = [c for c in df.columns if df[c].dtype == object]
        if not text_cols:
            raise ValueError("CSV 文件中未发现可用文本列。")
        return "\n".join(df[text_cols[0]].dropna().astype(str).tolist())
    raise ValueError("仅支持 .txt 或 .csv 文件。")


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    """Deduplicate strings while preserving their first-seen order."""

    seen = set()
    result: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
