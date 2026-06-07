"""TF-IDF keyword extraction.

The public extractor returns a research-friendly schema. Each keyword keeps the
method score, rank, algorithm parameters, and lightweight evidence that can be
reported in an experiment table or application note.
"""

from __future__ import annotations

from typing import List, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from .text_preprocess import preprocess_text


def extract_tfidf_keywords(
    texts: str | Sequence[str],
    top_k: int = 10,
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int | float = 1,
) -> List[dict]:
    """Extract top-k keywords with sklearn TfidfVectorizer.

    Supports both a single document and a document collection. For multiple
    documents, scores are averaged across documents.

    Args:
        texts: One document or a collection of documents.
        top_k: Number of keywords to return.
        ngram_range: Token n-gram range passed to TfidfVectorizer.
        min_df: Minimum document frequency threshold.

    Returns:
        A list of dictionaries with keyword, score, method, rank, parameters,
        and explanatory evidence.
    """

    docs = [texts] if isinstance(texts, str) else list(texts)
    if not docs:
        return []

    # sklearn 的 TfidfVectorizer 默认按英文空格切词。这里先用自定义预处理器
    # 完成中英文 token 化，再把 token 用空格拼回去，保证中文关键词也能被统计。
    processed = [preprocess_text(doc).tokens for doc in docs]
    tokenized_docs = [" ".join(tokens) for tokens in processed]
    if not any(tokenized_docs):
        return []

    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
    )
    matrix = vectorizer.fit_transform(tokenized_docs)
    feature_names = vectorizer.get_feature_names_out()
    # 多文档时取平均 TF-IDF，得到一个语料级关键词排序；单文档时等价于该文档分数。
    mean_scores = matrix.mean(axis=0).A1
    doc_freq = (matrix > 0).sum(axis=0).A1
    order = mean_scores.argsort()[::-1][:top_k]
    return [
        {
            "keyword": str(feature_names[i]),
            "score": float(mean_scores[i]),
            "method": "tfidf",
            "rank": rank,
            "parameters": {
                "top_k": top_k,
                "ngram_range": ngram_range,
                "min_df": min_df,
                "document_count": len(docs),
            },
            "evidence": {
                "mean_tfidf": float(mean_scores[i]),
                "document_frequency": int(doc_freq[i]),
            },
            "explanation": "TF-IDF score is the average term importance across the input document collection.",
        }
        for rank, i in enumerate(order, start=1)
        if mean_scores[i] > 0
    ]
