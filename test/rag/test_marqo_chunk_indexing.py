"""Trusted bulk-response fixtures; no Marqo client or network is constructed."""

from unittest.mock import Mock

import pytest

from src.rag.embedding_stores.marqo import ChunkIndexingError, MarqoChunkEmbeddingStore


def bulk(statuses, errors=False):
    return {
        "errors": errors,
        "processingTimeMs": 123,
        "index_name": "basic_nlp_rag",
        "items": [{"_id": f"private-id-{i}", "status": status} for i, status in enumerate(statuses)],
    }


def store_with_result(result):
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._index_name = "basic_nlp_rag"
    store._client = Mock()
    store._client.index.return_value.add_documents.return_value = result
    return store


@pytest.mark.parametrize(
    "result,count",
    [
        (bulk([200, 201]), 2),
        ([bulk([201] * 64), bulk([201] * 27)], 91),
        ([[bulk([201])], [bulk([200])]], 2),  # SDK server/multiprocess batching
        ({"items": [{"status": 201}]}, 1),  # Explicit item success is sufficient.
        ([], 0),
    ],
)
def test_success_preserves_sdk_batching_and_none_return(result, count):
    store = store_with_result(result)
    chunks = [{"text": "private document"}] * count
    assert store.add_chunks(chunks) is None
    store._client.index.return_value.add_documents.assert_called_once_with(
        documents=chunks, client_batch_size=64
    )


def test_rejected_batches_are_not_silently_successful_or_leaked():
    result = [bulk([400] * 64, errors=True), bulk([400] * 27, errors=True)]
    for batch in result:
        for item in batch["items"]:
            item.update(code="invalid_argument", error="private document with credential=SECRET")
    store = store_with_result(result)
    with pytest.raises(ChunkIndexingError) as caught:
        store.add_chunks([{"text": "private document"}] * 91)
    message = str(caught.value)
    assert "expected=91 reported=91 accepted=0 rejected=91 unknown=0 batch_errors=2" in message
    assert "400: 91" in message
    assert "'invalid_argument': 91" in message
    assert "private" not in message
    assert "SECRET" not in message


@pytest.mark.parametrize(
    "result",
    [
        None, {}, [], [None], [[[]]],
        {"errors": False},
        {"errors": False, "items": [None]},
        {"items": [{"_id": "private-id"}]},
        {"items": [{"status": "201"}]},
        {"items": [{"status": True}]},
        {"items": [{"status": 999}]},
        bulk([], errors=False),  # Missing items for requested chunk.
        bulk([201, 201]),  # Extra items also make correspondence ambiguous.
        bulk([201], errors=True),
        {"errors": "false", "items": [{"status": 201}]},
        {"items": [{"status": 201, "error": "private content"}]},
    ],
)
def test_missing_or_inconsistent_results_fail_closed(result):
    with pytest.raises(ChunkIndexingError, match="not confirmed"):
        store_with_result(result).add_chunks([{"text": "private"}])


def test_partial_failure_without_top_level_flag_and_untrusted_code():
    result = bulk([201, 400])
    result["items"][1].update(code="SECRET", error="private")
    with pytest.raises(ChunkIndexingError) as caught:
        store_with_result(result).add_chunks([{}, {}])
    assert "accepted=1 rejected=1" in str(caught.value)
    assert "other_or_missing" in str(caught.value)
    assert "SECRET" not in str(caught.value)
