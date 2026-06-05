from src.ensemble_keywords import extract_ensemble_keywords
from src.keyword_textrank import extract_textrank_keywords
from src.keyword_tfidf import extract_tfidf_keywords


TEXT = "检索增强生成连接外部知识库。大语言模型通过检索知识提升回答质量。"


def test_tfidf_keywords():
    results = extract_tfidf_keywords(TEXT, top_k=5)
    assert results
    assert all(item["method"] == "tfidf" for item in results)


def test_textrank_keywords():
    results = extract_textrank_keywords(TEXT, top_k=5)
    assert results
    assert all(item["method"] == "textrank" for item in results)


def test_ensemble_keywords():
    results = extract_ensemble_keywords(TEXT, top_k=5)
    assert results
    assert results[0]["method"] == "ensemble"
