import pickle

import networkx as nx
import numpy as np
import pytest
import spacy
from flask import Flask
from spacy.tokens import Doc, DocBin

from src.api.services.artifact_responses import graph_get_specific
from src.api.services.document_server import check_es_source_for_id
from src.core.data.factory import DataProcessingFactory
from src.core.documents import add_offset_to_documents_dicts_by_id, document_identity
from src.core.embedding_functions import SentenceEmbeddingsFactory
from src.core.graph.creation import GraphCreator


REFERENCE_A = {
    "dataSourceId": "clinical",
    "index": "reports-000001",
    "documentId": "es-1",
}
REFERENCE_B = {
    "dataSourceId": "clinical",
    "index": "reports-000002",
    "documentId": "es-2",
}
UPLOAD_REFERENCE = {"uploadId": "upload-1", "documentId": "entry-1"}


def test_document_offsets_aggregate_by_complete_reference_not_display_id():
    documents = []
    add_offset_to_documents_dicts_by_id(
        documents, "same-display", (0, 4), {"reference": REFERENCE_A, "doc_index": 0}
    )
    add_offset_to_documents_dicts_by_id(
        documents, "same-display", (5, 9), {"reference": REFERENCE_B, "doc_index": 1}
    )
    add_offset_to_documents_dicts_by_id(
        documents, "different-display", (10, 14), {"reference": REFERENCE_A, "doc_index": 0}
    )

    assert len(documents) == 2
    assert documents[0] == {
        "id": "same-display",
        "reference": REFERENCE_A,
        "doc_index": 0,
        "offsets": [(0, 4), (10, 14)],
    }
    assert documents[1]["reference"] == REFERENCE_B
    assert isinstance(documents[1]["doc_index"], int)


def test_reference_free_and_incomplete_variants_do_not_masquerade_as_complete():
    documents = []
    add_offset_to_documents_dicts_by_id(documents, "legacy", (0, 1))
    add_offset_to_documents_dicts_by_id(documents, "legacy", (1, 2))
    add_offset_to_documents_dicts_by_id(
        documents,
        "legacy",
        (2, 3),
        {"reference": {"dataSourceId": "clinical", "documentId": "es-1"}},
    )
    add_offset_to_documents_dicts_by_id(
        documents,
        "legacy",
        (3, 4),
        {"reference": REFERENCE_A, "uploadReference": UPLOAD_REFERENCE},
    )

    assert [document["offsets"] for document in documents] == [
        [(0, 1), (1, 2)],
        [(2, 3)],
        [(3, 4)],
    ]


def test_complete_reference_with_incomplete_upload_reference_is_not_canonical():
    clean = {"id": "display", "reference": REFERENCE_A}
    mixed = {
        **clean,
        "uploadReference": {"uploadId": "upload-1"},
    }

    assert document_identity(clean) != document_identity(mixed)
    assert document_identity(mixed)[0] == "noncanonical"


def test_complete_upload_reference_with_incomplete_reference_is_not_canonical():
    clean = {"id": "display", "uploadReference": UPLOAD_REFERENCE}
    mixed = {
        **clean,
        "reference": {"dataSourceId": "clinical", "documentId": "es-1"},
    }

    assert document_identity(clean) != document_identity(mixed)
    assert document_identity(mixed)[0] == "noncanonical"


@pytest.mark.parametrize(
    ("provenance_key", "provenance"),
    (("uploadReference", UPLOAD_REFERENCE), ("reference", REFERENCE_A)),
)
def test_process_documents_docbin_chunks_and_pickle_preserve_provenance(
    tmp_path, provenance_key, provenance
):
    processing = object.__new__(DataProcessingFactory.DataProcessing)
    processing._data_entries = [
        {
            "id": "display",
            "name": "document.txt",
            "content": "heart failure",
            "label": "topic",
            provenance_key: provenance,
        }
    ]
    processing._true_labels_dict = {}
    processing._true_labels = []
    processing._text_id_to_doc_name = {}
    processing._processed_docs = []
    processing._chunk_set_dicts = []
    processing._document_chunk_matrix = []
    processing._document_process_config = None
    processing._view = None
    processing._prepend_head = False
    processing._use_lemma = False
    processing._head_only = False
    processing._chunk_boundary = "<chunk-boundary/>"
    processing._options_key = (None, None, None)

    nlp = spacy.blank("en")
    nlp.tokenizer = lambda text: Doc(
        nlp.vocab,
        words=text.split(),
        heads=[1, 1],
        deps=["compound", "ROOT"],
        pos=["NOUN", "NOUN"],
    )
    processing._process_documents(
        pipeline=nlp, omit_negated_chunks=False, n_process=1
    )
    doc = processing._processed_docs[0]
    assert doc._.doc_index == 0
    assert isinstance(doc._.doc_index, int)
    assert getattr(
        doc._, "upload_reference" if provenance_key == "uploadReference" else "reference"
    ) == provenance

    docbin_path = tmp_path / "processing.spacy"
    DocBin(docs=[doc], store_user_data=True).to_disk(docbin_path)
    restored = list(DocBin().from_disk(docbin_path).get_docs(nlp.vocab))[0]
    assert getattr(
        restored._,
        "upload_reference" if provenance_key == "uploadReference" else "reference",
    ) == provenance
    assert restored._.doc_index == 0

    processing._chunk_set_dicts = []
    processing._options_key = (None, None, None)
    chunks = processing._build_chunk_set_dicts(
        data=[restored],
        prepend_head=False,
        use_lemma=False,
        head_only=False,
        omit_negated_chunks=False,
    )
    assert chunks[0]["doc"][0][provenance_key] == provenance
    assert chunks[0]["doc"][0]["doc_index"] == 0

    pickle_path = tmp_path / "chunks.pickle"
    with pickle_path.open("wb") as output:
        pickle.dump(chunks, output)
    with pickle_path.open("rb") as source:
        assert pickle.load(source) == chunks


@pytest.mark.parametrize(
    ("provenance_key", "provenance"),
    (("uploadReference", UPLOAD_REFERENCE), ("reference", REFERENCE_A)),
)
def test_phrase_merge_and_graph_pickle_json_preserve_provenance(
    tmp_path, provenance_key, provenance
):
    chunks = [
        {
            "text": "heart failure",
            "doc": [
                {
                    "id": "display",
                    provenance_key: provenance,
                    "doc_index": 0,
                    "offsets": [(0, 5)],
                }
            ],
        },
        {
            "text": "cardiac failure",
            "doc": [
                {
                    "id": "other-display",
                    provenance_key: provenance,
                    "doc_index": 0,
                    "offsets": [(6, 12)],
                }
            ],
        },
    ]
    creator = GraphCreator(chunks, np.zeros((2, 2)))
    merged = creator._combine_docs([0, 1], np.array([0]), np.array([1]))[0]
    assert merged[0]["offsets"] == [(0, 5), (6, 12)]
    assert merged[0][provenance_key] == provenance

    graph = nx.Graph()
    graph.add_node("phrase", documents=merged)
    process = "synthetic"
    process_path = tmp_path / process
    process_path.mkdir()
    with (process_path / f"{process}_graph.pickle").open("wb") as output:
        pickle.dump([graph], output)

    app = Flask(__name__)
    with app.app_context():
        response = graph_get_specific(process, 0, tmp_path)
        payload = response.get_json()
    assert payload["nodes"][0]["documents"][0][provenance_key] == provenance


def test_server_hit_uses_concrete_index_and_id_without_replacing_display_id():
    result = check_es_source_for_id(
        {
            "_index": "reports-000007",
            "_id": "es-918",
            "_source": {"id": "report-42", "content": "text"},
        },
        "id",
        "clinical",
    )
    assert result["id"] == "report-42"
    assert result["reference"] == {
        "dataSourceId": "clinical",
        "index": "reports-000007",
        "documentId": "es-918",
    }


def test_server_hit_rejects_missing_or_empty_identity_in_provenance_mode():
    valid_hit = {
        "_index": "reports-000007",
        "_id": "es-918",
        "_source": {"id": "report-42"},
    }
    malformed_cases = (
        ({"_id": "es-918", "_source": {"id": "report-42"}}, "clinical"),
        (
            {"_index": "", "_id": "es-918", "_source": {"id": "report-42"}},
            "clinical",
        ),
        (
            {"_index": "reports-000007", "_source": {"id": "report-42"}},
            "clinical",
        ),
        (
            {"_index": "reports-000007", "_id": "", "_source": {"id": "report-42"}},
            "clinical",
        ),
        (valid_hit, ""),
    )
    for malformed_hit, data_source_id in malformed_cases:
        try:
            check_es_source_for_id(malformed_hit, "id", data_source_id)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed provenance hit was not rejected")


def test_server_hit_retains_legacy_behavior_without_provenance_mode():
    result = check_es_source_for_id(
        {"_source": {"id": "report-42", "content": "text"}}, "id"
    )

    assert result == {"id": "report-42", "content": "text"}


def test_vector_store_documents_keep_document_provenance_not_store_index():
    class FakeStore:
        _index_name = "embeddings-index"

        @staticmethod
        def _doc_representation(did, vec, cont, metadata):
            return {"_id": str(did), "phrase": cont, "vector": list(vec), **metadata}

    document = {
        "id": "report-42",
        "reference": REFERENCE_A,
        "doc_index": 0,
        "offsets": [(0, 4)],
    }
    stored = SentenceEmbeddingsFactory._vector_store_documents(
        FakeStore(), np.array([[0.1, 0.2]]), [{"text": "term", "doc": [document]}]
    )
    assert stored[0]["documents"] == [document]
    assert stored[0]["documents"][0]["reference"]["index"] != "embeddings-index"
