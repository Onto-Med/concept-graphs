"""RAG vector-store service helpers."""

import logging
import pathlib
from inspect import getfullargspec
from pydoc import locate
from typing import cast

from src.common.parsing import string_conformity
from src.pipeline.load_utils import FactoryLoader
from src.pipeline.status import StepsName
from src.rag.embedding_stores.base import ChunkEmbeddingStore
from src.rag.embedding_stores.marqo import ChunkIndexingError
from src.rag.index_state import IndexState, marker_path, write_marker
from src.rag.provenance import (
    PROVENANCE_FIELDS,
    ProvenanceError,
    flatten,
    grouping_identity,
    validate_index_settings,
)
from src.rag.text_splitters import PreprocessedSpacyTextSplitter


def initialize_chunk_vectorstore(
    process_name: str,
    config: dict | None,
    chunk_store: str = "src.rag.embedding_stores.marqo.MarqoChunkEmbeddingStore",
    force_init: bool = False,
):
    process_name = string_conformity(process_name)
    if config is None:
        config = {"index_settings": None}
    else:
        config = dict(config)
    if config.get("index_settings", None) is None or len(config["index_settings"]) == 0:
        config["index_settings"] = {
            "type": "structured",
            "model": "hf/multilingual-e5-base",
            "normalizeEmbeddings": True,
            "textPreprocessing": {
                "splitLength": 3,
                "splitOverlap": 1,
                "splitMethod": "sentence",
            },
            "allFields": [
                {
                    "name": "doc_id",
                    "type": "text",
                    "features": ["lexical_search", "filter"],
                },
                {
                    "name": "doc_name",
                    "type": "text",
                    "features": ["lexical_search", "filter"],
                },
                {
                    "name": "chunk_index",
                    "type": "int",
                    "features": ["filter"],
                },
                {
                    "name": "chunk_start",
                    "type": "int",
                    "features": ["filter"],
                },
                {
                    "name": "chunk_end",
                    "type": "int",
                    "features": ["filter"],
                },
                {"name": "text", "type": "text", "features": ["lexical_search"]},
                *[{"name": key, "type": "text", "features": ["filter"]}
                  for key in PROVENANCE_FIELDS],
            ],
            "tensorFields": ["text"],
        }
    # Defaults include the flat exact-provenance schema; custom settings are never rewritten.
    validate_index_settings(config["index_settings"])
    index_name = f"{process_name}_rag"
    url = config.pop("url", "http://localhost")
    port = config.pop("port", 8882)
    logging.info(
        "[initialize_chunk_vectorstore] Initializing RAG vector store index='%s' force_init=%s",
        index_name,
        force_init,
    )
    chunk_store: ChunkEmbeddingStore = cast(
        ChunkEmbeddingStore, locate(chunk_store)
    ).from_config(
        index_name=index_name,
        url=url,
        port=port,
        # Reset only in the fill attempt, after durable invalidation.
        force_init=False,
        **config,
    )
    try:
        logging.info(
            "[initialize_chunk_vectorstore] RAG vector store index='%s' filled=%s",
            index_name,
            chunk_store.is_filled(),
        )
    except Exception as exc:
        logging.warning(
            "[initialize_chunk_vectorstore] Could not inspect RAG vector store index='%s': %s",
            index_name,
            _failure_detail(exc),
        )
    return chunk_store


def _exception_class_name(exc: BaseException) -> str:
    name = type(exc).__name__
    if name.isascii() and name.isidentifier() and len(name) <= 80:
        return name
    return "Exception"


def _exception_cause_metadata(exc: BaseException) -> str:
    """Only bounded type names/errno; never stringify exceptions or their args."""
    pending = [exc]
    seen = {id(exc)}
    classes = [_exception_class_name(exc)]
    first_errno = None
    argument_links = 0
    for current in pending:  # At most seven distinct exception objects, including exc.
        attributes = BaseException.__dict__["__dict__"].__get__(current)
        number = (
            OSError.errno.__get__(current)
            if issubclass(type(current), OSError)
            else dict.get(attributes, "errno")
        )
        if first_errno is None and type(number) is int and 1 <= number <= 65535:
            first_errno = number
        name = _exception_class_name(current)
        if name not in classes:
            classes.append(name)
        # Built-in descriptors/instance dict avoid custom exception properties.
        children = [
            BaseException.__cause__.__get__(current),
            BaseException.__context__.__get__(current),
            dict.get(attributes, "reason"),
        ]
        arguments = BaseException.args.__get__(current)
        for argument in tuple.__getitem__(arguments, slice(4)):
            if issubclass(type(argument), BaseException) and argument_links < 4:
                children.append(argument)
                argument_links += 1
        for child in children:
            if len(pending) == 7:
                break
            if issubclass(type(child), BaseException) and id(child) not in seen:
                seen.add(id(child))
                pending.append(child)
    detail = f" cause_classes={'>'.join(classes[1:])}" if len(classes) > 1 else ""
    if first_errno is not None:
        detail += f" errno={first_errno}"
    return detail


def _failure_detail(exc: Exception) -> str:
    if isinstance(exc, ProvenanceError):
        return "RAG provenance/index contract incompatible; complete valid retained references and compatible settings are required."
    if isinstance(exc, ChunkIndexingError):
        return str(exc)
    detail = f"exception_class={_exception_class_name(exc)}"
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
        detail += f" status_code={int(status)}"
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in {
        "backend_timeout_error", "backend_communication_error", "invalid_argument",
        "invalid_field_name", "index_not_found", "internal", "bad_request",
        "response_not_in_json_format", "unhandled_error",
    }:
        detail += f" code={code}"
    return (
        detail + _exception_cause_metadata(exc)
        + "; details omitted. Check Marqo error logs and index settings."
    )


def fill_chunk_vectorstore(process: str, rag, storage, pipeline, **kwargs) -> bool:
    """One explicit fill attempt; durable failure survives late server writes/restarts."""
    process = string_conformity(process)
    active = rag.active_by_process.get(process)
    if active is None or active.initializing:
        return False
    active.mark_not_ready()
    active.initializing = True
    state = None
    stage = "preparation"
    try:
        state = IndexState(storage, process, active.vectorstore, kwargs.get("splitter"))
        state.write("incomplete")  # Must succeed before reset or upsert.
        if kwargs.pop("reset_index", False):
            stage = "reset"
            active.vectorstore.reset_index()
            state = IndexState(storage, process, active.vectorstore, kwargs.get("splitter"))
            state.write("incomplete")
        active.vectorstore.validate_contract()
        if active.vectorstore.document_count() != 0:
            raise ChunkIndexingError("Nonempty unverified RAG index; an explicit force rebuild decision is required.")
        if getattr(active.vectorstore, "confirms_chunk_acceptance", False) is not True:
            raise ChunkIndexingError("Chunk store cannot confirm per-item bulk acceptance; RAG remains unverified.")
        active.initializing = False  # The worker below owns the running fill flag.
        return _fill_chunk_vectorstore(process, rag, storage, pipeline, state=state, **kwargs)
    except Exception as exc:
        error = f"RAG indexing failed for process '{process}' during {stage}: {_failure_detail(exc)}"
        logging.error("[fill_chunk_vectorstore] %s", error)
        active.mark_not_ready(error)
        return False
    finally:
        if not active.ready:
            active.initializing = False
            try:
                if state is not None:
                    state.write("failed", state.expected_count)
                else:
                    write_marker(marker_path(storage, process), "failed")
            except OSError:
                # No reset/upsert is allowed until the initial incomplete write succeeds.
                logging.error("[fill_chunk_vectorstore] Could not persist failed RAG state; RAG remains not ready.")


def _fill_chunk_vectorstore(process: str, rag, storage, pipeline, state: IndexState, **kwargs) -> bool:
    """

    :param process:
    :param app_context:
    :param kwargs: e.g. splitter=splitter-config-dict
    :return:
    """
    process = string_conformity(process)
    logging.info(
        "[fill_chunk_vectorstore] Starting RAG indexing for process '%s'.", process
    )
    _splitter_class = PreprocessedSpacyTextSplitter
    _split_options = {
        "doc_metadata_key": kwargs.get("splitter", {}).pop(
            "doc_metadata_key", "doc_id"
        ),
        "keep_metadata": kwargs.get("splitter", {}).pop(
            "keep_metadata", ["doc_id", "doc_name", "reference", "upload_reference", "doc_index"]
        ),
    }
    _splitter_options = {
        k: v
        for k, v in kwargs.pop(
            "splitter", {"chunk_size": 400, "chunk_overlap": 100}
        ).items()
        if k in getfullargspec(_splitter_class).args
    }
    _rag = rag.active_by_process.get(process)
    if _rag is None:
        logging.error(
            "[fill_chunk_vectorstore] No RAG initialized for process '%s'.", process
        )
        return False
    if not _rag.initializing:
        _rag.initializing = True
        data_path = str(pathlib.Path(storage.file_storage_dir, process).resolve())
        logging.info(
            "[fill_chunk_vectorstore] Loading DATA object for process '%s' from '%s'. Active pipeline keys: %s",
            process,
            data_path,
            list(pipeline.active_objects.keys()),
        )
        data_obj = FactoryLoader.with_active_objects(
            data_path,
            process,
            pipeline.active_objects,
            StepsName.DATA,
        )
        if data_obj is None:
            error = (
                f"Data object not initialized for process '{process}'. "
                "Run/load the pipeline data step before initializing RAG."
            )
            logging.error("[fill_chunk_vectorstore] %s", error)
            _rag.mark_not_ready(error)
            return False
        processed_docs = getattr(data_obj, "processed_docs", None)
        logging.info(
            "[fill_chunk_vectorstore] Loaded DATA object type=%s processed_docs=%s",
            type(data_obj).__name__,
            "missing" if processed_docs is None else len(processed_docs),
        )
        splitter = _splitter_class(**_splitter_options)

        try:
            documents = list(
                splitter.split_preprocessed_sentences(
                    data_obj.processed_docs, **_split_options,
                    grouping_identity=lambda doc: grouping_identity(doc, state.binding),
                )
            )
        except (AttributeError, TypeError, ValueError) as exc:
            error = f"Could not split processed documents for RAG process '{process}': {_failure_detail(exc)}"
            logging.error("[fill_chunk_vectorstore] %s", error)
            _rag.mark_not_ready(error)
            return False

        logging.info(
            "[fill_chunk_vectorstore] Split process '%s' into %s document chunk groups.",
            process,
            len(documents),
        )
        _field = "text"
        chunks = []
        for chunk_group, metadata in documents:
            kept_metadata = {
                key: metadata.get(key)
                for key in _split_options.get("keep_metadata", [])
                if key in metadata
            }
            # Validate again at serialization; malformed provenance is never missing provenance.
            provenance = flatten(metadata, state.binding)
            chunk_offsets = metadata.get("chunk_offsets", [])
            for chunk_index, chunk in enumerate(chunk_group):
                chunk_start, chunk_end = (
                    chunk_offsets[chunk_index]
                    if chunk_index < len(chunk_offsets)
                    else (None, None)
                )
                chunk_metadata = {"chunk_index": chunk_index}
                if chunk_start is not None:
                    chunk_metadata["chunk_start"] = chunk_start
                if chunk_end is not None:
                    chunk_metadata["chunk_end"] = chunk_end
                chunks.append(
                    dict(
                        {_field: chunk},
                        **chunk_metadata,
                        **{k: v for k, v in kept_metadata.items() if k in {"doc_id", "doc_name"} and v is not None},
                        **provenance,
                    )
                )
        logging.info(
            "[fill_chunk_vectorstore] Prepared %s chunks for RAG index '%s'.",
            len(chunks),
            getattr(_rag.vectorstore, "index_name", f"{process}_rag"),
        )
        state.expected_count = len(chunks)
        if not chunks:
            error = f"No RAG chunks were produced for process '{process}'."
            logging.error("[fill_chunk_vectorstore] %s", error)
            _rag.mark_not_ready(error)
            return False

        state.write("incomplete", len(chunks))
        stage = "submission"
        try:
            _rag.vectorstore.add_chunks(chunks)
            stage = "verification"
            logging.info(
                "[fill_chunk_vectorstore] Submitted %s chunks to RAG index '%s'.",
                len(chunks),
                getattr(_rag.vectorstore, "index_name", f"{process}_rag"),
            )

            document_count = _rag.vectorstore.document_count()
            if type(document_count) is not int or document_count != len(chunks):
                raise ChunkIndexingError(
                    f"RAG document count={document_count if type(document_count) is int else 'invalid'} "
                    f"does not match expected chunk count={len(chunks)}; "
                    "ingestion is incomplete or not yet visible. No automatic retry performed."
                )
            _rag.vectorstore.validate_contract()
            if not state.unchanged():
                raise ChunkIndexingError("RAG DATA artifacts or store settings changed during indexing; completion refused.")
            state.write("complete", len(chunks))
        except Exception as exc:
            # SDK/server exception messages may contain documents, URLs or credentials.
            error = f"RAG indexing failed for process '{process}' during {stage}: {_failure_detail(exc)}"
            logging.error("[fill_chunk_vectorstore] %s", error)
            _rag.mark_not_ready(error)
            return False

        logging.info(
            "[fill_chunk_vectorstore] Finished RAG indexing for process '%s'. vectorstore_filled=True document_count=%s",
            process,
            document_count,
        )
        _rag.mark_ready()
        return True
    else:
        logging.warning("[fill_chunk_vectorstore] Already initializing")
        return False
