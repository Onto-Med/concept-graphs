"""Local filter-structure/SDK regressions; no upstream parser execution or network."""

import math
import re
from unittest.mock import Mock

import pytest

from src.rag.embedding_stores import marqo
from src.rag.provenance import MAX_REFERENCES, RETRIEVAL_LIMIT


def parse_binary_filter(expression):
    """Iteratively verify leaf | '(' expression ' OR ' expression ')'."""
    token_pattern = re.compile(r"sourcekey:[0-9a-f]{64}|\(|\)| OR ")
    stack = []
    leaves = []
    root_depth = None
    nodes = 0

    def add_child(depth):
        nonlocal root_depth
        if stack:
            assert len(stack[-1]) in (0, 2), "Expected exactly two OR operands"
            stack[-1].append(depth)
        else:
            assert root_depth is None, "Unexpected second root"
            root_depth = depth

    position = 0
    while position < len(expression):
        match = token_pattern.match(expression, position)
        assert match is not None, "Unexpected filter syntax"
        token = match.group()
        position = match.end()
        if token == "(":
            if stack:
                assert len(stack[-1]) in (0, 2), "Unexpected expression"
            else:
                assert root_depth is None, "Unexpected second root"
            stack.append([])
        elif token == " OR ":
            assert stack and len(stack[-1]) == 1, "Expected one left operand"
            stack[-1].append("OR")
        elif token == ")":
            assert stack, "Unexpected closing parenthesis"
            children = stack.pop()
            assert len(children) == 3 and children[1] == "OR", "Expected binary OR node"
            left_depth, _, right_depth = children
            assert abs(left_depth - right_depth) <= 1, "Unbalanced OR subtree"
            nodes += 1
            add_child(1 + max(left_depth, right_depth))
        else:
            leaves.append(token.removeprefix("sourcekey:"))
            add_child(0)

    assert not stack and root_depth is not None, "Incomplete filter expression"
    assert nodes == len(leaves) - 1
    return leaves, root_depth


def store_with_hits(hits=None):
    store = marqo.MarqoChunkEmbeddingStore.__new__(marqo.MarqoChunkEmbeddingStore)
    store._index_name = "generated-index"
    store._client = Mock()
    search = store._client.index.return_value.search
    search.return_value = {"hits": [] if hits is None else hits}
    return store, search


@pytest.mark.parametrize("count", [1, 2, 3, 5, 63, MAX_REFERENCES])
def test_exact_filter_is_binary_balanced_and_preserves_every_key_in_order(count):
    keys = [f"{index:064x}" for index in range(count)]
    store, search = store_with_hits()
    assert store.get_chunks("question", {"sourcekey": keys}, limit=15) == []
    search.assert_called_once()
    query = search.call_args.kwargs
    assert search.call_args.args == ("question",)
    assert set(query) == {"search_method", "limit", "hybrid_parameters", "filter_string"}
    assert query["search_method"] == "HYBRID"
    assert query["hybrid_parameters"] == {"alpha": 0.6}
    assert query["limit"] == 15
    expression = query["filter_string"]
    leaves, depth = parse_binary_filter(expression)
    assert leaves == keys
    assert len(set(leaves)) == count
    assert depth == math.ceil(math.log2(count))
    assert len(expression.encode()) <= 1024 * 1024
    if count == MAX_REFERENCES:
        assert depth == 14
        assert len(expression.encode()) == 799994


def test_structure_fixture_rejects_previous_flat_chain_and_skewed_binary_chain():
    leaves = [f"sourcekey:{index:064x}" for index in range(5)]
    flat = "(" + " OR ".join(leaves) + ")"
    skewed = leaves[-1]
    for leaf in reversed(leaves[:-1]):
        skewed = f"({leaf} OR {skewed})"
    for expression in (flat, skewed):
        with pytest.raises(AssertionError):
            parse_binary_filter(expression)


def test_stable_dedup_precedes_balancing_without_reordering_scope():
    keys = [f"{index:064x}" for index in (9, 2, 9, 7, 2, 8, 7)]
    store, search = store_with_hits([{"text": "generated passage"}])
    assert store.get_chunks("question", {"sourcekey": keys}, limit=7) == [{"text": "generated passage"}]
    leaves, depth = parse_binary_filter(search.call_args.kwargs["filter_string"])
    assert leaves == list(dict.fromkeys(keys))
    assert depth == 2
    assert search.call_args.kwargs["limit"] == 7
    search.assert_called_once()


def test_empty_keys_return_without_building_or_searching(monkeypatch):
    store, search = store_with_hits()
    builder = Mock(side_effect=AssertionError("Empty scope must not be encoded"))
    monkeypatch.setattr(marqo, "_balanced_sourcekey_filter", builder)
    assert store.get_chunks("question", {"sourcekey": []}) == []
    builder.assert_not_called()
    search.assert_not_called()


@pytest.mark.parametrize("filter_by", [
    {}, {"doc_id": ["raw-id"]}, {"sourcekey": None}, {"sourcekey": "0" * 64},
    {"sourcekey": ["0" * 63]}, {"sourcekey": ["A" * 64]},
    {"sourcekey": [None]}, {"sourcekey": ["raw-id OR sourcekey:*"]},
    {"sourcekey": ["0" * 64], "unknown": []},
    {"sourcekey": ["0" * 64] * (MAX_REFERENCES + 1)},
])
def test_invalid_or_over_cardinality_keys_never_build_or_search(monkeypatch, filter_by):
    store, search = store_with_hits()
    builder = Mock(side_effect=AssertionError("Validate before building"))
    monkeypatch.setattr(marqo, "_balanced_sourcekey_filter", builder)
    with pytest.raises(ValueError):
        store.get_chunks("question", filter_by)
    builder.assert_not_called()
    search.assert_not_called()


@pytest.mark.parametrize("limit", [0, RETRIEVAL_LIMIT + 1, True, 1.5, "15"])
def test_invalid_retrieval_bound_never_searches(limit):
    store, search = store_with_hits()
    with pytest.raises(ValueError):
        store.get_chunks("question", {"sourcekey": ["0" * 64]}, limit=limit)
    search.assert_not_called()


def test_encoded_size_check_still_rejects_after_complete_build_without_fallback(monkeypatch):
    store, search = store_with_hits()
    # Force the otherwise unreachable byte boundary with a controlled builder stub.
    # Multibyte text distinguishes byte length from character length.
    builder = Mock(return_value="é" * (512 * 1024 + 1))
    monkeypatch.setattr(marqo, "_balanced_sourcekey_filter", builder)
    with pytest.raises(ValueError, match="size limit"):
        store.get_chunks("question", {"sourcekey": ["0" * 64]})
    builder.assert_called_once_with(["0" * 64])
    search.assert_not_called()


@pytest.mark.parametrize("hits", [None, {}, ["passage"] * (RETRIEVAL_LIMIT + 1)])
def test_invalid_response_count_never_retries_unrestricted(hits):
    store, search = store_with_hits()
    search.return_value = {"hits": hits}
    with pytest.raises(ValueError, match="bounded search response"):
        store.get_chunks("question", {"sourcekey": ["0" * 64]}, limit=15)
    search.assert_called_once()
    assert "filter_string" in search.call_args.kwargs


def test_corpus_search_contract_is_unchanged():
    store, search = store_with_hits()
    assert store.get_chunks("question", limit=15) == []
    search.assert_called_once_with("question", search_method="HYBRID", limit=15,
                                   hybrid_parameters={"alpha": 0.6})
