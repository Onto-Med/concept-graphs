"""Strict RAG identities. Display IDs and source names are never identity evidence."""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictStr, field_validator, model_validator

FORMAT = "exact-provenance-passages-v2"
PROVENANCE_FIELDS = (
    "sourcekind", "sourcekey", "datasourceid", "sourceindex", "sourcedocumentid",
    "uploadid", "uploaddocumentid",
)
MAX_REFERENCES = 10000
MAX_BODY_BYTES = 4 * 1024 * 1024
RETRIEVAL_LIMIT = 15


class ProvenanceError(ValueError):
    """Unsafe or incompatible provenance (message contains no submitted values)."""


class DocumentReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    dataSourceId: StrictStr
    index: StrictStr
    documentId: StrictStr

    @field_validator("dataSourceId", "index", "documentId")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Identity must be nonblank")
        return value


class QuestionScope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scope: Literal["corpus", "documents"]
    documentReferences: list[DocumentReference] | None = None

    @model_validator(mode="after")
    def conditional_scope(self):
        present = "documentReferences" in self.model_fields_set
        if self.scope == "corpus" and present:
            raise ValueError("Corpus forbids documentReferences")
        if self.scope == "documents" and (not present or self.documentReferences is None):
            raise ValueError("Documents requires an array")
        if self.documentReferences is not None and len(self.documentReferences) > MAX_REFERENCES:
            raise ValueError("Reference cardinality exceeds local limit")
        return self


def identity(reference=None, upload_reference=None):
    if reference is not None and upload_reference is not None:
        raise ProvenanceError("Conflicting retained provenance")
    if reference is not None:
        try:
            ref = DocumentReference.model_validate(reference)
        except ValueError:
            raise ProvenanceError("Invalid retained server provenance") from None
        return ("server", ref.dataSourceId, ref.index, ref.documentId)
    if upload_reference is not None:
        if (not isinstance(upload_reference, dict)
                or set(upload_reference) != {"uploadId", "documentId"}
                or any(not isinstance(v, str) or not v.strip() for v in upload_reference.values())):
            raise ProvenanceError("Invalid retained upload provenance")
        return ("upload", upload_reference["uploadId"], upload_reference["documentId"])
    return None


def source_key(source):
    """Standard-library digest of a tagged canonical tuple, solely an opaque identifier."""
    return hashlib.sha256(json.dumps(source, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def check_binding(source, binding):
    if binding is None:
        if source is not None:
            raise ProvenanceError("Bound provenance requires a persisted process input binding")
    elif binding["kind"] == "server":
        if source is None or source[0] != "server" or source[1] != binding["dataSourceId"]:
            raise ProvenanceError("Server RAG requires complete retained references matching its datasource")
        # The configured input may be an alias, not the concrete reference index.
    elif source is None or source[0] != "upload" or source[1] != binding["uploadId"]:
        raise ProvenanceError("Upload provenance does not match process input")


def grouping_identity(doc, binding):
    ext = getattr(doc, "_", None)
    source = identity(getattr(ext, "reference", None), getattr(ext, "upload_reference", None))
    check_binding(source, binding)
    if source is not None:
        return source
    index = getattr(ext, "doc_index", None)
    if type(index) is not int or index < 0:
        raise ProvenanceError("Unbound corpus requires a retained document index")
    return ("unbound", index)


def flatten(metadata, binding):
    source = identity(metadata.get("reference"), metadata.get("upload_reference"))
    check_binding(source, binding)
    fields = {key: "" for key in PROVENANCE_FIELDS}
    if source is None:
        index = metadata.get("doc_index")
        if type(index) is not int or index < 0:
            raise ProvenanceError("Unbound corpus requires a retained document index")
        source = ("unbound", index)
    fields.update(sourcekind=source[0], sourcekey=source_key(source))
    if source[0] == "server":
        fields.update(zip(("datasourceid", "sourceindex", "sourcedocumentid"), source[1:]))
    elif source[0] == "upload":
        fields.update(zip(("uploadid", "uploaddocumentid"), source[1:]))
    else:
        # Local index is necessary to validate the unbound key after retrieval.
        fields["sourcedocumentid"] = str(source[1])
    return fields


def passage_source(metadata, binding, allowlist=None):
    """Validate every returned passage, including all redundant flat fields/key."""
    kind = metadata.get("sourcekind")
    inactive_fields = {
        "server": ("uploadid", "uploaddocumentid"),
        "upload": ("datasourceid", "sourceindex", "sourcedocumentid"),
        "unbound": ("datasourceid", "sourceindex", "uploadid", "uploaddocumentid"),
    }
    if type(kind) is not str or kind not in inactive_fields:
        raise ProvenanceError("Unknown indexed provenance kind")
    # Marqo may omit empty strings. Restore only absent inactive placeholders,
    # locally: active identity/key fields and explicitly supplied values stay strict.
    metadata = dict(metadata)
    for key in inactive_fields[kind]:
        metadata.setdefault(key, "")
    if any(type(metadata.get(k)) is not str for k in PROVENANCE_FIELDS):
        raise ProvenanceError("Missing indexed provenance fields")
    reference = upload = None
    if kind == "server":
        reference = dict(zip(("dataSourceId", "index", "documentId"),
                             (metadata[k] for k in ("datasourceid", "sourceindex", "sourcedocumentid"))))
    elif kind == "upload":
        upload = {"uploadId": metadata["uploadid"], "documentId": metadata["uploaddocumentid"]}
    elif kind != "unbound":
        raise ProvenanceError("Unknown indexed provenance kind")
    source = identity(reference, upload)
    local = {"reference": reference, "upload_reference": upload}
    if kind == "unbound":
        try:
            local["doc_index"] = int(metadata["sourcedocumentid"])
        except ValueError:
            raise ProvenanceError("Invalid unbound provenance") from None
    if flatten(local, binding) != {k: metadata[k] for k in PROVENANCE_FIELDS}:
        raise ProvenanceError("Indexed provenance/key conflict")
    if allowlist is not None and (source is None or source not in allowlist):
        raise ProvenanceError("Retrieved passage is outside the exact document allowlist")
    result = {}
    if reference is not None:
        result["reference"] = reference
    if upload is not None:
        result["uploadReference"] = upload
    return result


def validate_index_settings(settings):
    """Both selected and actual structured settings must support this wire format."""
    if not isinstance(settings, dict) or settings.get("type") != "structured":
        raise ProvenanceError("RAG requires structured index settings")
    fields = settings.get("allFields", [])
    if not isinstance(fields, list) or any(
        not isinstance(f, dict) or type(f.get("name")) is not str for f in fields
    ):
        raise ProvenanceError("Invalid structured fields")
    by_name = {f.get("name"): f for f in fields}
    if len(by_name) != len(fields):
        raise ProvenanceError("Duplicate structured fields")
    required = {**{k: "text" for k in (*PROVENANCE_FIELDS, "doc_id", "doc_name", "text")},
                **{k: "int" for k in ("chunk_index", "chunk_start", "chunk_end")}}
    for key, typ in required.items():
        field = by_name.get(key, {})
        features = field.get("features", [])
        if (field.get("type") != typ or not isinstance(features, list)
                or (key == "sourcekey" and "filter" not in features)
                or (key == "text" and "lexical_search" not in features)):
            raise ProvenanceError("RAG index field types/filter features are incompatible")
    if not isinstance(settings.get("tensorFields"), list) or "text" not in settings["tensorFields"]:
        raise ProvenanceError("RAG requires the text tensor field")
