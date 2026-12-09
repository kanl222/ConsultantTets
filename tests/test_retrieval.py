from src.retrieval.search import tokenize_ru


def test_tokenize_ru_lemmatizes_russian_words() -> None:
    tokens_a = tokenize_ru("Приказами министерства утверждены правила")
    tokens_b = tokenize_ru("Приказ министерство утвердить правило")

    assert "приказ" in tokens_a
    assert "приказ" in tokens_b
    assert "министерство" in tokens_a
    assert "министерство" in tokens_b
