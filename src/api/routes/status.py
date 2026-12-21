"""Routes for external service and RAG status checks."""

from flask import Blueprint, jsonify, request

from src.api.responses import HTTPResponses
from src.api.services.document_server import check_data_server, get_data_server_config
from src.api.services.rag_vectorstore import _failure_detail
from src.common.parsing import string_conformity
from src.rag.index_state import IndexState


def create_status_blueprint(app, rag, storage=None):
    """Create the blueprint for document-server and RAG status routes."""
    blueprint = Blueprint("status_routes", __name__)

    @blueprint.route("/status/document-server", methods=["POST", "GET"])
    def get_data_server():
        if request.method == "POST":
            if request.headers.get("Content-Type") == "application/json":
                document_server_config = request.json
            else:
                document_server_config = request.files.get(
                    "document_server_config", False
                )
            if not document_server_config:
                return jsonify(
                    name="document server check",
                    status="No document server config file provided",
                ), int(HTTPResponses.BAD_REQUEST)
            base_config = get_data_server_config(document_server_config, app)
            if not check_data_server(base_config):
                return (
                    jsonify(
                        f"There is no data server at the specified location ({base_config}) or its index '{base_config['index']}' contains no data."
                    ),
                    int(HTTPResponses.NOT_FOUND),
                )
            return (
                jsonify(
                    f"Data server reachable under: '{base_config['url']}:{base_config['port']}' with index '{base_config['index']}'"
                ),
                int(HTTPResponses.OK),
            )
        if request.method == "GET":
            return jsonify("Method 'GET' not yet implemented.")
        return jsonify(f"Method not supported: '{request.method}'.")

    @blueprint.route("/status/rag", methods=["GET"])
    def get_rag_status():
        process = string_conformity(request.args.get("process", "default"))
        active_rag = rag.active_by_process.get(process)
        if active_rag is not None:
            vectorstore_index = getattr(active_rag.vectorstore, "index_name", None)
            document_count = None
            verified = False
            exact_scope = False
            try:
                vectorstore_filled = active_rag.vectorstore.is_filled()
                document_count_getter = getattr(
                    active_rag.vectorstore, "document_count", None
                )
                if document_count_getter is not None:
                    document_count = document_count_getter()
                if active_rag.ready and storage is not None:
                    state = IndexState(storage, process, active_rag.vectorstore)
                    verified = state.matches_complete(document_count)
                    exact_scope = verified and state.binding is not None and state.binding["kind"] == "server"
            except Exception as exc:
                vectorstore_filled = False
                error = f"Could not inspect RAG vector store: {_failure_detail(exc)}"
            else:
                error = active_rag.error
                if active_rag.ready and not verified:
                    error = "RAG completion evidence is no longer compatible; explicit initialization/rebuild may be required."
            return jsonify(
                active=active_rag.ready and vectorstore_filled and verified,
                supportsExactDocumentScope=active_rag.ready and vectorstore_filled and exact_scope,
                name=process,
                error=error,
                initializing=active_rag.initializing,
                vectorstore_filled=vectorstore_filled,
                vectorstore_index=vectorstore_index,
                vectorstore_document_count=document_count,
            ), int(HTTPResponses.OK)
        err_string = "The RAG component is not initialized for this process."
        return jsonify(active=False, supportsExactDocumentScope=False, name=process, error=err_string), int(
            HTTPResponses.NOT_FOUND
        )

    return blueprint
