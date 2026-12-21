"""Routes for RAG initialization and question answering."""

import json
import logging
from operator import itemgetter
from threading import RLock

from flask import Blueprint, jsonify, request

from src.api.context import ActiveRAG
from src.api.request_parsing import get_doc_ids, parse_rag_config_json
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
                    return jsonify(error), int(HTTPResponses.INTERNAL_SERVER_ERROR)
            return jsonify(
                f"Wrong content type '{request.headers.get('Content-Type')}'; need 'application/json'"
            ), int(HTTPResponses.BAD_REQUEST)
        return jsonify(f"Method not supported: '{request.method}'."), int(
            HTTPResponses.BAD_REQUEST
        )

    @blueprint.route("/rag/question", methods=["GET", "POST"])
    def rag_question():
        doc_ids = []
        doc_part_limit = 15
        if (
            request.method == "POST"
            and request.headers.get("Content-Type") == "application/json"
            and request.json is not None
        ):
            doc_ids = get_doc_ids(request.json)
            doc_part_limit = request.json.get("limit", 15)
        if request.method in ["GET", "POST"]:
            process = string_conformity(request.args.get("process", "default"))
            active_rag = rag.active_by_process.get(process)
            if active_rag is None or not active_rag.ready:
                return jsonify(
                    "No active and ready rag component found for this process."
                    " You need to initialize it first and wait for it to be ready."
                ), int(HTTPResponses.NOT_FOUND)
            question = request.args.get("q", request.args.get("question", False))
            language = active_rag.rag.language
            if not question:
                return jsonify("No question supplied."), int(HTTPResponses.BAD_REQUEST)

            chunks = active_rag.vectorstore.get_chunks(
                question,
                filter_by={"doc_id": doc_ids} if len(doc_ids) > 0 else None,
                limit=doc_part_limit,
            )
            if not chunks:
                logging.warning(
                    "RAG vector store returned no chunks for process '%s'.", process
                )
                return jsonify(
                    answer=no_source_answer(language),
                    info=json.dumps({}, ensure_ascii=False),
                ), int(HTTPResponses.OK)

            documents = list(
                zip(
                    *itemgetter(1, -1)(
                        extract_text_from_highlights(
                            chunks,
                            token_limit=150,
                            lang=language,
                        )
                    )
                )
            )
            rag_documents = active_rag.rag.documents_from(documents, concat_by="doc_id")
            if not rag_documents:
                logging.warning(
                    "RAG chunk extraction produced no source documents for process '%s'.",
                    process,
                )
                return jsonify(
                    answer=no_source_answer(language),
                    info=json.dumps({}, ensure_ascii=False),
                ), int(HTTPResponses.OK)

            success, answer = active_rag.rag.build_and_invoke(
                question, documents=rag_documents
            )
            reference = {k: v.metadata for k, v in rag_documents.items()}
            if success:
                return jsonify(
                    answer=answer, info=json.dumps(reference, ensure_ascii=False)
                ), int(HTTPResponses.OK)
            logging.error("[RAG Question]: %s", answer)
            return jsonify(error=answer), int(HTTPResponses.INTERNAL_SERVER_ERROR)
        return jsonify(f"Method not supported: '{request.method}'."), int(
            HTTPResponses.BAD_REQUEST
        )

    return blueprint
