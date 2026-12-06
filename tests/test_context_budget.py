from copy import deepcopy

import pytest

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.tools.context_budget import (
    apply_context_budget,
)


def make_result(chunk_id, text, score=0.9):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "score": score,
        "source_url": "https://www.sec.gov/",
    }


@pytest.mark.parametrize("max_chars", [0, -1, -100])
def test_invalid_budget(max_chars):
    with pytest.raises(InvalidInputError):
        apply_context_budget([], max_chars=max_chars)


def test_empty_results():
    assert apply_context_budget([]) == []


def test_all_chunks_fit():
    results = [
        make_result("c1", "abc"),
        make_result("c2", "def"),
    ]

    assert apply_context_budget(results, 10) == results


def test_exact_budget():
    results = [
        make_result("c1", "abc"),
        make_result("c2", "def"),
        make_result("c3", "ghi"),
    ]

    assert apply_context_budget(results, 6) == results[:2]


def test_first_chunk_exceeds_budget():
    results = [
        make_result("c1", "abcdefgh"),
        make_result("c2", "xyz"),
    ]

    output = apply_context_budget(results, 4)

    assert len(output) == 1
    assert output[0]["text"] == "abcd"


def test_cumulative_truncation():
    results = [
        make_result("c1", "abc"),
        make_result("c2", "defgh"),
        make_result("c3", "xyz"),
    ]

    output = apply_context_budget(results, 6)

    assert len(output) == 2
    assert output[0]["text"] == "abc"
    assert output[1]["text"] == "def"


def test_later_oversized_chunk():
    results = [
        make_result("c1", "abc"),
        make_result("c2", "x" * 100),
    ]

    output = apply_context_budget(results, 10)

    assert len(output) == 2
    assert output[1]["text"] == "x" * 7


def test_metadata_preserved():
    result = make_result("c1", "abcdefgh", score=0.85)

    output = apply_context_budget([result], 3)

    assert output[0] == {
        **result,
        "text": "abc",
    }


def test_original_results_not_modified():
    results = [
        make_result("c1", "abc"),
        make_result("c2", "defgh"),
    ]

    original = deepcopy(results)

    output = apply_context_budget(results, 5)

    assert results == original
    assert output[0] is not results[0]
    assert output[1] is not results[1]


@pytest.mark.parametrize(
    "max_chars",
    [1, 3, 5, 10, 20, 100],
)
def test_total_length_never_exceeds_budget(max_chars):
    results = [
        make_result("c1", "a" * 3),
        make_result("c2", "b" * 7),
        make_result("c3", "c" * 15),
    ]

    output = apply_context_budget(results, max_chars)

    total_chars = sum(len(r["text"]) for r in output)

    assert total_chars <= max_chars
    assert total_chars == min(max_chars, 25)


def test_ranked_order_preserved():
    results = [
        make_result("c3", "abc", 0.95),
        make_result("c1", "def", 0.85),
        make_result("c2", "ghi", 0.75),
    ]

    output = apply_context_budget(results, 7)

    assert [r["chunk_id"] for r in output] == [
        "c3",
        "c1",
        "c2",
    ]


def test_unicode_text():
    results = [make_result("c1", "苹果公司财报")]

    output = apply_context_budget(results, 4)

    assert output[0]["text"] == "苹果公司"
