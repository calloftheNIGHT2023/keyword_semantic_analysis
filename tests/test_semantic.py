from src.semantic_analysis import analyze_text_semantics
from src.summarizer import extractive_summary


TEXT = "大语言模型可以理解复杂语义。检索增强生成能够补充外部知识。多智能体系统可以协作完成复杂任务。"


def test_semantic_analysis_outputs_matrix():
    result = analyze_text_semantics(TEXT, keywords=["检索", "智能体"])
    assert len(result["sentences"]) == 3
    assert len(result["similarity_matrix"]) == 3
    assert result["core_sentence"]
    assert "检索" in result["keyword_related_sentences"]


def test_extractive_summary():
    summary = extractive_summary(TEXT, top_n=2)
    assert len(summary) == 2
