from src.text_preprocess import contains_chinese, preprocess_text


def test_chinese_preprocess_keeps_meaningful_tokens():
    result = preprocess_text("大语言模型正在推动检索增强生成。")
    assert contains_chinese(result.original_text)
    assert result.tokens
    assert "模型" in result.tokens or "语言" in result.tokens or "大语言" in result.tokens


def test_english_preprocess_removes_stopwords():
    result = preprocess_text("The agent can retrieve relevant documents and generate answers.")
    assert "the" not in result.tokens
    assert "agent" in result.tokens
