"""Document-related helper functions."""

import json


def _complete_reference(reference: object) -> tuple | None:
    if not isinstance(reference, dict):
        return None
    keys = ("dataSourceId", "index", "documentId")
    if not all(reference.get(key) not in (None, "") for key in keys):
        return None
    return tuple(reference[key] for key in keys)


def _complete_upload_reference(upload_reference: object) -> tuple | None:
    if not isinstance(upload_reference, dict):
        return None
    keys = ("uploadId", "documentId")
    if not all(upload_reference.get(key) not in (None, "") for key in keys):
        return None
    return tuple(upload_reference[key] for key in keys)


def document_identity(document: dict) -> tuple:
    """Return the exact stable identity used when aggregating provenance.

    Complete server/upload references take precedence over display IDs. Invalid or
    mixed provenance is kept distinct rather than being mistaken for a complete
    reference; reference-free legacy documents retain their ID-based behaviour.
    """
    reference = _complete_reference(document.get("reference"))
    upload_reference = _complete_upload_reference(document.get("uploadReference"))
    if reference is not None and "uploadReference" not in document:
        return ("reference", *reference)
    if upload_reference is not None and "reference" not in document:
        return ("uploadReference", *upload_reference)
    if reference is None and upload_reference is None:
        if "reference" not in document and "uploadReference" not in document:
            return ("id", document.get("id"))
    return (
        "noncanonical",
        document.get("id"),
        json.dumps(document.get("reference"), sort_keys=True, default=str),
        json.dumps(document.get("uploadReference"), sort_keys=True, default=str),
    )


def add_offset_to_documents_dicts_by_id(
    documents: list[dict],
    doc_id: str,
    offset: tuple[int, int],
    document: dict | None = None,
):
    """Add an offset, aggregating by complete reference when one is available."""
    new_document = {"id": doc_id}
    if document is not None:
        for key in ("reference", "uploadReference", "doc_index"):
            if key in document and document[key] is not None:
                new_document[key] = document[key]
    identity = document_identity(new_document)
    for existing_document in documents:
        if identity == document_identity(existing_document):
            existing_document.setdefault("offsets", []).append(offset)
            return
    new_document["offsets"] = [offset]
    documents.append(new_document)
