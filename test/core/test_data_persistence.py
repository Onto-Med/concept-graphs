"""Tiny generated fixtures only: no corpus artifacts or downloaded NLP models."""

import spacy
from spacy.tokens import Doc

from src.common.io import load_pickle
from src.core.data import factory
from src.core.data.factory import DataProcessingFactory
from src.pipeline.load_utils import FactoryLoader
from src.pipeline.status import StepsName
from src.rag.text_splitters import PreprocessedSpacyTextSplitter


def test_saved_data_keeps_live_docs_and_hydrates_disk_cache(tmp_path, monkeypatch):
    nlp = spacy.blank("en")
    nlp.tokenizer = lambda text: Doc(
        nlp.vocab,
        words=text.split(),
        spaces=[True, False],
        heads=[1, 1],
        deps=["compound", "ROOT"],
        pos=["NOUN", "NOUN"],
    )
    monkeypatch.setattr(factory, "load_spacy_model", lambda *args: nlp)
    process = "basic_nlp"
    data = DataProcessingFactory.create(
        pipeline=nlp,
        base_data=[
            {
                "id": "fixture-id",
                "name": "fixture.txt",
                "content": "heart failure",
                "label": "topic",
                "reference": {
                    "dataSourceId": "fixture-source",
                    "documentId": "fixture-document",
                    "relativePath": "fixture.txt",
                },
            }
        ],
        cache_path=tmp_path,
        cache_name=f"{process}_data",
        omit_negated_chunks=False,
    )
    # Only unpickle the trusted artifact generated above. Raw pickle is slim;
    # the supported loader must attach its DocBin before use.
    raw = load_pickle(tmp_path / f"{process}_data.pickle")
    assert raw.processed_docs == []
    assert data.data_chunk_sets
    assert raw.data_chunk_sets == data.data_chunk_sets

    cold_cache = {}
    restored = FactoryLoader.with_active_objects(
        str(tmp_path), process, cold_cache, StepsName.DATA
    )
    assert len(restored.processed_docs) == 1
    assert restored.processed_docs[0].text == "heart failure"
    assert restored.processed_docs[0]._.reference["documentId"] == "fixture-document"

    # The fresh pipeline result is cached by BaseUtil. RAG prefers that object
    # over disk, so saving must not empty its processed_docs in the first place.
    warm_cache = {process: {StepsName.DATA: data}}
    active = FactoryLoader.with_active_objects(
        str(tmp_path), process, warm_cache, StepsName.DATA
    )
    assert active is data
    assert len(active.processed_docs) == 1
    assert (
        active.processed_docs[0]._.reference == restored.processed_docs[0]._.reference
    )
    splitter = PreprocessedSpacyTextSplitter(chunk_size=100, chunk_overlap=0)
    for result in (active, restored):
        chunks, metadata = next(
            splitter.split_preprocessed_sentences(
                result.processed_docs, "doc_id", keep_metadata=["doc_id", "doc_name"]
            )
        )
        assert chunks == ["heart failure"]
        assert metadata["doc_id"] == "fixture-id"
        assert metadata["doc_name"] == "fixture.txt"
        assert metadata["chunk_offsets"] == [(0, 13)]
