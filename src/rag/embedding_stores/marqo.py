import re
from collections import Counter
from typing import Any

from marqo import Client

from src.rag.embedding_stores.base import ChunkEmbeddingStore
from src.rag.index_state import store_identity
from src.rag.marqo_rag_utils import ResultsFields
from src.rag.provenance import MAX_REFERENCES, RETRIEVAL_LIMIT, validate_index_settings


def _balanced_sourcekey_filter(keys: list[str]) -> str:
    """Group validated, unique keys into a binary OR tree of logarithmic depth."""
    if not keys:
        raise ValueError("An exact source filter requires at least one key")

    def group(start: int, end: int) -> str:
        if end - start == 1:
            return f"sourcekey:{keys[start]}"
        middle = (start + end) // 2
        return f"({group(start, middle)} OR {group(middle, end)})"

    return group(0, len(keys))


class ChunkIndexingError(RuntimeError):
    """Indexing failed or its bulk response did not confirm every chunk."""


def _validate_add_documents_result(result: Any, expected_count: int) -> None:
    """Validate SDK dict/client-/server-batched results without exposing content."""
    accepted = rejected = reported = batch_errors = malformed = 0
    failure_statuses: Counter = Counter()
    error_codes: Counter = Counter()
    # Only public, known error identifiers may leave the response boundary.
    safe_codes = {
        "invalid_argument", "invalid_field_name", "invalid_document_id",
        "invalid_index_name", "index_not_found", "bad_request", "internal",
        "backend_communication_error", "unsupported_operation",
    }

    def inspect(value: Any) -> None:
        nonlocal accepted, rejected, reported, batch_errors, malformed
        if isinstance(value, list):
            if not value:
                malformed += 1
            for child in value:
                inspect(child)
            return
        if not isinstance(value, dict):
            malformed += 1
            return
        if value.get("errors") is True:
            batch_errors += 1
        elif "errors" in value and value["errors"] is not False:
            malformed += 1
        items = value.get("items")
        if not isinstance(items, list):
            malformed += 1
            return
        reported += len(items)
        for item in items:
            if not isinstance(item, dict):
                malformed += 1
                continue
            status = item.get("status")
            if type(status) is not int or not 100 <= status <= 599:
                malformed += 1
                continue
            if 200 <= status < 300 and not item.get("error") and not item.get("code"):
                accepted += 1
            else:
                rejected += 1
                failure_statuses[status] += 1
                code = item.get("code")
                error_codes[code if isinstance(code, str) and code in safe_codes else "other_or_missing"] += 1

    if result == [] and expected_count == 0:
        return
    inspect(result)
    if accepted != expected_count or reported != expected_count or rejected or batch_errors or malformed:
        unknown = max(expected_count - accepted - rejected, 0)
        raise ChunkIndexingError(
            "Marqo chunk indexing not confirmed: "
            f"expected={expected_count} reported={reported} accepted={accepted} "
            f"rejected={rejected} unknown={unknown} batch_errors={batch_errors} malformed={malformed} "
            f"failure_statuses={dict(failure_statuses)} error_codes={dict(error_codes)}. "
            "Check Marqo error logs and index settings; response messages and IDs omitted."
        )


class MarqoChunkEmbeddingStore(ChunkEmbeddingStore):
    confirms_chunk_acceptance = True

    def __init__(
        self,
        index_name: str,
        url: str = "http://localhost",
        port: int = 8882,
        config: dict[str, Any] | None = None,
    ):
        self._endpoint = f"{url}:{port}"
        self._client: Client | None = Client(url=self._endpoint)
        self._index_name: str = index_name
        self._config: dict = config if config is not None else {}

    @property
    def index_name(self) -> str:
        return self._index_name

    def completion_identity(self) -> str:
        return store_identity(
            self._endpoint, self._index_name, self._config,
            self._client.index(self._index_name).get_settings(),
        )

    def validate_contract(self) -> None:
        validate_index_settings(self._config)
        validate_index_settings(self._client.index(self._index_name).get_settings())

    def document_count(self) -> int:
        return self._client.index(self._index_name).get_stats()["numberOfDocuments"]

    def _init_index(self):
        self._client.create_index(
            index_name=self._index_name, settings_dict=self._config
        )

    def _has_index(self):
        return any(
            [
                (self._index_name == d["indexName"])
                for d in self._client.get_indexes()["results"]
            ]
        )

    @classmethod
    def from_config(
        cls,
        index_name: str,
        url: str = "http://localhost",
        port: int = 8882,
        index_settings: dict[str, Any] = None,
        force_init: bool = False,
    ) -> "MarqoChunkEmbeddingStore":
        if index_settings is None:
            index_settings = {}
        validate_index_settings(index_settings)
        _store = cls(index_name, url, port, index_settings)
        if not _store._has_index():
            _store._init_index()
        else:
            if force_init:
                _store.reset_index(index_settings)
        return _store

    def is_filled(self) -> bool:
        return self.document_count() > 0

    def reset_index(self, with_settings: dict[str, Any] | None = None) -> None:
        _settings = (
            (self._config or self._client.get_index(self._index_name).get_settings())
            if with_settings is None
            else with_settings
        )
        self._client.delete_index(self._index_name, wait_for_readiness=True)
        self._client.create_index(index_name=self._index_name, settings_dict=_settings)

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        # field: str = "text"
    ):
        result = self._client.index(self._index_name).add_documents(
            documents=chunks,
            # tensor_fields=[field],
            client_batch_size=64,
        )
        _validate_add_documents_result(result, expected_count=len(chunks))

    def get_chunks(
        self,
        question: str,
        filter_by: dict[str, list[str]] | None = None,
        limit: int = 10,
    ) -> list[Any]:
        if type(limit) is not int or not 1 <= limit <= RETRIEVAL_LIMIT:
            raise ValueError("Invalid server retrieval bound")
        search_kwargs = {
            "search_method": "HYBRID", "limit": limit,
            "hybrid_parameters": {"alpha": 0.6},
        }
        if filter_by is not None:
            if not isinstance(filter_by, dict) or set(filter_by) != {"sourcekey"}:
                raise ValueError("Only exact sourcekey filtering is supported")
            keys = filter_by["sourcekey"]
            if not isinstance(keys, list) or len(keys) > MAX_REFERENCES or any(
                not isinstance(key, str) or re.fullmatch(r"[0-9a-f]{64}", key) is None for key in keys
            ):
                raise ValueError("Invalid exact source keys")
            if not keys:
                return []
            # Official Marqo DSL: field:value equality, uppercase OR, grouped clauses.
            # https://docs.marqo.ai/other-resources/guides/filter-dsl/
            # Current docs, not a version-specific/live 2.24.4 interoperability proof.
            # Marqo preserves these binary groups when serializing Vespa YQL.
            # A flat OR becomes a linear-depth tree and can overflow the YQL parser.
            expression = _balanced_sourcekey_filter(list(dict.fromkeys(keys)))
            if len(expression.encode()) > 1024 * 1024:
                raise ValueError("Exact source filter exceeds local size limit")
            search_kwargs["filter_string"] = expression
        # One bounded ranked search; never paginate overlapping offsets or retry unrestricted.
        result = self._client.index(self._index_name).search(question, **search_kwargs)
        hits = result.get(ResultsFields.hits)
        if not isinstance(hits, list) or len(hits) > limit:
            raise ValueError("Invalid bounded search response")
        return hits
