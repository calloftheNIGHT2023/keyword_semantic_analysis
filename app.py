"""Streamlit app for keyword extraction and semantic analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ensemble_keywords import extract_ensemble_keywords
from src.keyword_embedding import extract_embedding_keywords
from src.keyword_textrank import extract_textrank_keywords
from src.keyword_tfidf import extract_tfidf_keywords
from src.semantic_analysis import analyze_text_semantics
from src.summarizer import extractive_summary_with_evidence
from src.utils import read_uploaded_text


def load_sample(path: str) -> str:
    """Load a bundled sample text."""

    return (ROOT / path).read_text(encoding="utf-8")


def get_keywords(text: str, method: str, top_k: int, window_size: int, diversity: float) -> list[dict]:
    """Dispatch keyword extraction by selected method."""

    if method == "TF-IDF":
        return extract_tfidf_keywords(text, top_k=top_k)
    if method == "TextRank":
        return extract_textrank_keywords(text, top_k=top_k, window_size=window_size)
    if method == "Embedding":
        return extract_embedding_keywords(text, top_k=top_k, diversity=diversity)
    return extract_ensemble_keywords(text, top_k=top_k)


st.set_page_config(page_title="Keyword Semantic Analysis", layout="wide")
st.title("面向中文文本的关键词抽取与语义分析系统")

with st.sidebar:
    st.header("Input")
    sample_choice = st.selectbox("示例文本", ["空白", "中文 AI 示例", "英文 AI 示例"])
    method = st.selectbox("关键词抽取方法", ["Ensemble", "TF-IDF", "TextRank", "Embedding"])
    top_k = st.slider("Top-K 关键词", min_value=3, max_value=30, value=10)
    summary_n = st.slider("摘要句子数", min_value=1, max_value=5, value=3)
    st.header("Research Parameters")
    window_size = st.slider("TextRank 共现窗口", min_value=2, max_value=10, value=4)
    diversity = st.slider("Embedding MMR 多样性", min_value=0.0, max_value=0.8, value=0.35, step=0.05)
    cluster_threshold = st.slider("句子聚类阈值", min_value=0.1, max_value=0.9, value=0.42, step=0.02)
    csv_text_column = st.text_input("CSV 文本列名（可选）", value="")

default_text = ""
if sample_choice == "中文 AI 示例":
    default_text = load_sample("data/sample_texts/ai_sample_zh.txt")
elif sample_choice == "英文 AI 示例":
    default_text = load_sample("data/sample_texts/ai_sample_en.txt")

uploaded_file = st.file_uploader("上传 .txt 或 .csv 文件", type=["txt", "csv"])
uploaded_text = ""
if uploaded_file is not None:
    try:
        uploaded_text = read_uploaded_text(uploaded_file, uploaded_file.name, csv_text_column or None)
    except Exception as exc:
        st.warning(f"文件读取失败：{exc}")

text = st.text_area("输入文本", value=uploaded_text or default_text, height=220)

if st.button("开始分析", type="primary") and text.strip():
    with st.spinner("正在进行关键词抽取与语义分析..."):
        keywords = get_keywords(text, method, top_k, window_size, diversity)
        keyword_terms = [item["keyword"] for item in keywords]
        semantic = analyze_text_semantics(text, keyword_terms, cluster_threshold=cluster_threshold)
        summary_result = extractive_summary_with_evidence(text, top_n=summary_n)
        summary = summary_result["summary"]

    st.subheader("关键词结果")
    if keywords:
        df_keywords = pd.DataFrame(keywords)
        if "sources" in df_keywords.columns:
            df_keywords["sources"] = df_keywords["sources"].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)
        st.dataframe(df_keywords, use_container_width=True)
        with st.expander("算法参数与可解释证据"):
            st.json(keywords)
        fig_bar = px.bar(
            df_keywords.sort_values("score", ascending=True),
            x="score",
            y="keyword",
            orientation="h",
            color="method",
            title="Keyword Scores",
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("未抽取到关键词，请尝试输入更长文本。")

    left, right = st.columns(2)
    with left:
        st.subheader("核心句子")
        st.write(semantic["core_sentence"] or "暂无")
        st.caption(
            f"score={semantic.get('core_sentence_score', 0):.4f}, "
            f"backend={semantic.get('embedding_backend', 'unknown')}"
        )
    with right:
        st.subheader("抽取式摘要")
        st.write("\n\n".join(summary) if summary else "暂无")
        with st.expander("摘要选择证据"):
            st.json(summary_result)

    st.subheader("句子语义相似度热力图")
    if semantic["similarity_matrix"]:
        labels = [f"S{i + 1}" for i in range(len(semantic["sentences"]))]
        fig_heatmap = px.imshow(
            semantic["similarity_matrix"],
            x=labels,
            y=labels,
            color_continuous_scale="Viridis",
            aspect="auto",
            title="Sentence Similarity Matrix",
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)

    st.subheader("关键词相关句子")
    if semantic["keyword_related_sentences"]:
        rows = [
            {"keyword": kw, "sentence": item["sentence"], "score": item["score"]}
            for kw, item in semantic["keyword_related_sentences"].items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("主题聚类结果")
    with st.expander("语义分析参数与解释"):
        st.json({"parameters": semantic.get("parameters", {}), "explanation": semantic.get("explanation", {})})
    for idx, cluster in enumerate(semantic["clusters"], start=1):
        with st.expander(f"主题组 {idx}: {cluster['representative_sentence'][:40]}"):
            st.write("代表句：", cluster["representative_sentence"])
            st.write("关键词：", "，".join(cluster["keywords"]) if cluster["keywords"] else "暂无")
            st.write("句子：")
            for sentence in cluster["sentences"]:
                st.markdown(f"- {sentence}")
elif not text.strip():
    st.info("请输入文本或上传文件后开始分析。")
