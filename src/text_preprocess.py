"""Text preprocessing utilities for Chinese and English documents."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Iterable, List

try:
    import jieba
except Exception:  # pragma: no cover - fallback for very small environments
    jieba = None


CHINESE_STOPWORDS = {
    "的", "了", "和", "是", "在", "就", "都", "而", "及", "与", "着", "或", "一个",
    "没有", "我们", "你们", "他们", "它们", "以及", "通过", "进行", "可以", "能够",
    "这种", "这些", "那些", "对于", "由于", "因此", "同时", "其中", "并且", "如果",
}

ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "without", "for",
    "to", "of", "in", "on", "at", "by", "from", "as", "is", "are", "was", "were",
    "be", "been", "being", "this", "that", "these", "those", "it", "its", "they",
    "their", "we", "our", "you", "your", "can", "could", "should", "would", "may",
    "might", "will", "about", "into", "than", "then",
}

PUNCTUATION = set(string.punctuation) | set("，。！？；：、“”‘’（）【】《》—…·、")


@dataclass
class PreprocessResult:
    """Container for one document's preprocessing result."""

    original_text: str
    clean_text: str
    tokens: List[str]


def contains_chinese(text: str) -> bool:
    """Return True when text contains at least one CJK character."""

    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def remove_punctuation(text: str) -> str:
    """Replace punctuation characters with spaces while preserving words."""

    if not text:
        return ""
    return "".join(" " if ch in PUNCTUATION else ch for ch in text)


def tokenize_chinese(text: str) -> List[str]:
    """Tokenize Chinese text with jieba, falling back to character chunks."""

    if not text:
        return []
    if jieba is not None:
        return [tok.strip() for tok in jieba.lcut(text) if tok.strip()]
    return re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+", text)


def tokenize_english(text: str) -> List[str]:
    """Tokenize English text using a lightweight regex tokenizer."""

    return re.findall(r"[A-Za-z][A-Za-z0-9_\-]*|\d+(?:\.\d+)?", text or "")


def normalize_token(token: str) -> str:
    """Normalize one token for downstream keyword extraction."""

    return token.strip().lower()


def preprocess_text(
    text: str,
    min_token_len: int = 2,
    extra_stopwords: Iterable[str] | None = None,
) -> PreprocessResult:
    """Clean and tokenize a Chinese or English text.

    The function keeps the original input, creates a punctuation-normalized
    clean string, and returns filtered tokens for keyword extraction.
    """

    # 预处理阶段保留 original/clean/tokens 三种形态，方便后续调试：
    # original 用于展示，clean 用于向量化，tokens 用于关键词算法。
    original = text or ""
    no_punc = remove_punctuation(original)
    is_chinese = contains_chinese(no_punc)

    # 中英文采用不同 tokenizer：中文依赖 jieba 的词边界，英文用 regex 即可覆盖
    # 大多数基础场景。这个分支是跨语言 NLP pipeline 的最小可行设计。
    raw_tokens = tokenize_chinese(no_punc) if is_chinese else tokenize_english(no_punc)
    stopwords = set(CHINESE_STOPWORDS if is_chinese else ENGLISH_STOPWORDS)
    if extra_stopwords:
        stopwords.update(normalize_token(w) for w in extra_stopwords)

    tokens: List[str] = []
    for tok in raw_tokens:
        norm = normalize_token(tok)
        # 停用词、短 token 和纯标点会给关键词排序带来噪声，这里统一过滤。
        if not norm or norm in stopwords:
            continue
        if len(norm) < min_token_len:
            continue
        if all(ch in PUNCTUATION for ch in norm):
            continue
        tokens.append(norm)

    clean_text = " ".join(tokens)
    return PreprocessResult(original_text=original, clean_text=clean_text, tokens=tokens)


def preprocess_documents(texts: Iterable[str], min_token_len: int = 2) -> List[PreprocessResult]:
    """Preprocess a list of documents."""

    return [preprocess_text(text, min_token_len=min_token_len) for text in texts]
