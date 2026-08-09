from app.datasets import load_cases


def test_inline_dataset():
    cases = load_cases("inline", {"cases": [{"id": "a", "question": "2+2", "answer": "4"}]})
    assert cases[0].id == "a"
    assert cases[0].inputs == {"question": "2+2"}
    assert cases[0].expected == "4"
