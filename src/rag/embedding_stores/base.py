import abc
from typing import Any


class ChunkEmbeddingStore(metaclass=abc.ABCMeta):
    # Opt in only when add_chunks raises on every unconfirmed/failed bulk item.
    confirms_chunk_acceptance = False

    def completion_identity(self) -> str:
        """Stable endpoint/index/settings identity for durable completion checks."""
        raise NotImplementedError

    def validate_contract(self) -> None:
        """Require selected/actual schema and exact-key prefilter support, or refuse."""
        raise NotImplementedError

    def document_count(self) -> int:
        """Stored chunk document count, not the number of embedding vectors."""
        raise NotImplementedError

    @classmethod
    @abc.abstractmethod
    def from_config(
        cls,
        index_name: str,
        url: str,
        port: int,
        index_settings: dict[str, Any],
        force_init: bool,
    ):
        raise NotImplementedError

    @abc.abstractmethod
    def is_filled(self) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def reset_index(self):
        raise NotImplementedError

    @abc.abstractmethod
    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        # field: str
    ):
        raise NotImplementedError

    @abc.abstractmethod
    def get_chunks(
        self,
        question: str,
        filter_by: dict[str, list[str]] | None = None,
        limit: int = 10,
    ):
        raise NotImplementedError
