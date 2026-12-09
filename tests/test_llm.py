from src.llm.client import build_search_query, strip_thinking


def test_strip_thinking_removes_think_block() -> None:
    raw = "<think>Внутренние рассуждения модели\nстрока 2</think>\n\nГотовый ответ."
    assert strip_thinking(raw) == "Готовый ответ."


def test_build_search_query_includes_previous_user_question() -> None:
    history = [
        {"role": "user", "content": "Что такое приказ 1094н?"},
        {"role": "assistant", "content": "Это правила назначения лекарств."},
    ]
    query = build_search_query("А какие сроки действия рецепта?", history)
    assert "Что такое приказ 1094н?" in query
    assert "А какие сроки действия рецепта?" in query
