"""Routes for RAG initialization and question answering."""

import json
import logging
from operator import itemgetter
from pathlib import Path
from threading import RLock

from flask import Blueprint, jsonify, request
from pydantic import ValidationError
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from src.api.context import ActiveRAG
from src.api.request_parsing import parse_rag_config_json
from src.api.responses import HTTPResponses
from src.api.services.rag_vectorstore import (
    _failure_detail,
    fill_chunk_vectorstore,
    initialize_chunk_vectorstore,
)
from src.common.parsing import (
    get_bool_expression,
    string_conformity,
)
from src.common.threads import StoppableThread
from src.rag.index_state import IndexState, marker_path, write_marker
from src.rag.marqo_rag_utils import extract_text_from_highlights
from src.rag.provenance import (
    MAX_BODY_BYTES,
    RETRIEVAL_LIMIT,
    ProvenanceError,
    QuestionScope,
    check_binding,
    identity,
    passage_source,
    source_key,
)
from src.rag.rag import RAG, no_source_answer


def create_rag_blueprint(rag, processes, storage, pipeline):
    """Create the blueprint for RAG initialization and question routes."""
    blueprint = Blueprint("rag_routes", __name__)
    init_lock = RLock()  # Serialize guard/registration/start within this API process.

    @blueprint.route("/rag/init", methods=["POST"])
    def init_rag():
        with init_lock:
            return _init_rag()

    def _init_rag():
        if request.method == "POST":
            if request.headers.get("Content-Type") == "application/json":
                process = string_conformity(request.args.get("process", "default"))
                force_init = get_bool_expression(request.args.get("force", "false"))
                config = parse_rag_config_json(request.json)
                if config is None:
                    return jsonify("RAG config couldn't be parsed."), int(
                        HTTPResponses.BAD_REQUEST
                    )

                rag_thread_id = f"rag_fill_vectorstore_{process}"
                init_thread = processes.threads.get(rag_thread_id)
                if init_thread is not None and init_thread.is_alive():
                    return jsonify(
                        f"There already seems to be an initialization thread running for process {process}. Please wait for it to finish."
                    ), int(HTTPResponses.ACCEPTED)
                previous = rag.active_by_process.get(process)
                if previous is not None:
                    previous.mark_not_ready()
                invalidated = False
                try:
                    if force_init:
                        # Invalidate even if store construction/reset subsequently fails.
                        write_marker(marker_path(storage, process), "incomplete")
                        invalidated = True
                    vector_store = initialize_chunk_vectorstore(
                        process, config.vectorstore_server, force_init=force_init
                    )
                    active = ActiveRAG(rag=None, vectorstore=vector_store, process=process)
                    rag.active_by_process[process] = active
                    count = vector_store.document_count()
                    if type(count) is not int or count < 0:
                        raise ValueError("Invalid chunk document count")
                    state = None
                    verified = False
                    if count > 0 and not force_init:
                        try:
                            state = IndexState(storage, process, vector_store)
                            verified = state.matches_complete(count)
                        except Exception:
                            pass  # Missing/unreadable evidence is never proof of completion.
                    if count > 0 and not force_init and not verified:
                        error = (
                            "RAG index is nonempty but completion is unverified. "
                            "An explicit force/rebuild decision is required; this request made no index changes."
                        )
                        active.mark_not_ready(error)
                        return jsonify(error), int(HTTPResponses.CONFLICT)
                    if state is None:
                        state = IndexState(storage, process, vector_store)
                    chatter = config.chatter.pop(
                        "chatter", "src.rag.chatters.blablador.BlabladorChatter"
                    )
                    active.rag = RAG.with_chatter(
                        api_key=config.api_key, chatter=chatter,
                        language=config.language, **config.chatter,
                    ).with_prompt(lang=config.language, prompt_template_config=config.prompt_template)
                    if count == 0 or force_init:
                        state.write("incomplete")
                        invalidated = True
                        rag_init_thread = StoppableThread(
                            target_args=(process, rag, storage, pipeline),
                            target_kwargs={"reset_index": force_init},
                            group=None, target=fill_chunk_vectorstore, name=None,
                        )
                        processes.threads[rag_thread_id] = rag_init_thread
                        try:
                            rag_init_thread.start()
                        except Exception:
                            processes.threads.pop(rag_thread_id, None)
                            raise
                        return jsonify("Starting initializing RAG component."), int(HTTPResponses.OK)
                    active.mark_ready()
                    return jsonify("Initialized RAG component."), int(HTTPResponses.OK)
                except Exception as exc:
                    error = f"RAG initialization failed: {_failure_detail(exc)}"
                    active = rag.active_by_process.get(process)
                    if active is not None:
                        active.mark_not_ready(error)
                    if invalidated:
                        try:
                            write_marker(marker_path(storage, process), "failed")
                        except OSError:
                            pass  # No reset/upsert precedes a successful incomplete write.
                    logging.error("%s", error)
                    code = HTTPResponses.CONFLICT if isinstance(exc, ProvenanceError) else HTTPResponses.INTERNAL_SERVER_ERROR
                    return jsonify(error), int(code)
            return jsonify(
                f"Wrong content type '{request.headers.get('Content-Type')}'; need 'application/json'"
            ), int(HTTPResponses.BAD_REQUEST)
        return jsonify(f"Method not supported: '{request.method}'."), int(
            HTTPResponses.BAD_REQUEST
        )

    @blueprint.route("/rag/question", methods=["GET", "POST"])
    def rag_question():
        def error(code, message):
            return jsonify(code=code, message=message), code

        # No body, query or content-type ambiguity may broaden a requested scope.
        if any(key not in {"process", "q", "question"} or len(request.args.getlist(key)) != 1
               for key in request.args):
            return error(400, "Unsupported or repeated question query parameter.")
        if "q" in request.args and "question" in request.args:
            return error(400, "Conflicting question parameters.")
        question = request.args.get("q", request.args.get("question", ""))
        if not question.strip():
            return error(400, "A nonblank question is required.")
        # Read at most the local bound plus one byte, also for unknown-length bodies.
        if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
            return error(413, "Question payload exceeds the local size limit.")
        try:
            body = request.stream.read(MAX_BODY_BYTES + 1)
        except RequestEntityTooLarge:
            return error(413, "Question payload exceeds the local size limit.")
        except BadRequest:
            return error(400, "Invalid question payload.")
        if len(body) > MAX_BODY_BYTES:
            return error(413, "Question payload exceeds the local size limit.")
        try:
            if request.method == "GET":
                if body or request.content_type is not None:
                    return error(400, "GET question does not accept a body or content type.")
                scope = QuestionScope(scope="corpus")
            else:
                if not request.is_json or not body:
                    return error(400, "POST question requires a JSON scope object.")

                def unique_object(pairs):
                    value = {}
                    for key, item in pairs:
                        if key in value:
                            raise ValueError("Duplicate JSON property")
                        value[key] = item
                    return value

                scope = QuestionScope.model_validate(json.loads(body, object_pairs_hook=unique_object))
        except (ValidationError, ValueError, BadRequest, RecursionError):
            return error(400, "Invalid question scope, references or unsupported fields.")
        process = string_conformity(request.args.get("process", "default"))
        active = rag.active_by_process.get(process)
        if active is None:
            exists = (Path(storage.file_storage_dir) / process).is_dir()
            return error(409 if exists else 404, "RAG process is not initialized." if exists else "RAG process not found.")
        if not active.ready:
            return error(409, "RAG process is not ready; initialize a compatible verified index.")
        try:
            state = IndexState(storage, process, active.vectorstore)
            if not state.matches_complete(active.vectorstore.document_count()):
                raise ProvenanceError("RAG completion evidence is incompatible; explicit rebuild may be required")
            allowlist = None
            if scope.scope == "documents":
                allowlist = {identity(ref.model_dump()) for ref in scope.documentReferences}
                if allowlist:
                    if state.binding is None or state.binding["kind"] != "server":
                        raise ProvenanceError("Document references require a persisted server input binding")
                    for source in allowlist:
                        check_binding(source, state.binding)
            language = active.rag.language

            def no_sources():
                return jsonify(answer=no_source_answer(language), scope=scope.scope,
                               retrievalOutcome="no_sources", citations=[]), 200

            if allowlist == set():
                return no_sources()
            chunks = active.vectorstore.get_chunks(
                question, filter_by=None if allowlist is None else {"sourcekey": sorted(source_key(s) for s in allowlist)},
                limit=RETRIEVAL_LIMIT,
            )
            if not isinstance(chunks, list) or len(chunks) > RETRIEVAL_LIMIT:
                raise ProvenanceError("Invalid bounded passage response")
            for chunk in chunks:
                if not isinstance(chunk, dict) or type(chunk.get("text")) is not str:
                    raise ProvenanceError("Invalid indexed passage")
                passage_source(chunk, state.binding, allowlist)
                highlights = chunk.get("_highlights")
                if highlights is not None and (not isinstance(highlights, list) or any(
                    not isinstance(h, dict) or set(h) != {"text"} or type(h["text"]) is not str for h in highlights
                )):
                    raise ProvenanceError("Invalid passage highlights")
                if "doc_name" in chunk and type(chunk["doc_name"]) is not str:
                    raise ProvenanceError("Invalid passage name")
            if not chunks:
                return no_sources()
            texts, metadata = itemgetter(1, -1)(extract_text_from_highlights(chunks, token_limit=150, lang=language))
            if len(texts) != len(metadata) or len(texts) != len(chunks):
                raise ProvenanceError("Invalid extracted passage metadata")
            documents = []
            for text, meta in zip(texts, metadata):
                passage_source(meta, state.binding, allowlist)
                if not isinstance(text, str):
                    raise ProvenanceError("Invalid extracted passage text")
                if text.strip():
                    documents.append((text, meta))
            if not documents:
                return no_sources()
            rag_documents = active.rag.documents_from(documents, concat_by=None)
            if len(rag_documents) != len(documents):
                raise ProvenanceError("Passage associations were not preserved")
            citations = []
            for index, (marker, document) in enumerate(rag_documents.items()):
                citation = {"id": f"passage-{index}", **passage_source(document.metadata, state.binding, allowlist),
                            "snippet": documents[index][0]}
                if "doc_name" in document.metadata:
                    citation["documentName"] = document.metadata["doc_name"]
                citations.append((marker, citation))
            # Recheck source/settings/count immediately before constructing provider context.
            if not state.unchanged() or not state.matches_complete(active.vectorstore.document_count()):
                raise ProvenanceError("RAG state changed during retrieval")
        except ProvenanceError:
            return error(409, "RAG provenance, binding or index contract is incompatible.")
        except Exception as exc:
            logging.warning("RAG question preparation failed: %s", _failure_detail(exc))
            return error(409, "RAG source/index verification or retrieval failed.")
        try:
            success, answer = active.rag.build_and_invoke(question, documents=rag_documents)
            if not success or not isinstance(answer, str):
                return error(500, "RAG answer provider failed.")
        except Exception as exc:
            logging.warning("RAG answer provider failed: %s", _failure_detail(exc))
            return error(500, "RAG answer provider failed.")
        result = []
        for marker, citation in citations:
            if isinstance(marker, str) and marker and marker in answer:
                citation["marker"] = marker
            result.append(citation)
        return jsonify(answer=answer, scope=scope.scope, retrievalOutcome="sources_found", citations=result), 200

    return blueprint
