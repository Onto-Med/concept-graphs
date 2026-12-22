"""Synthetic-only read compatibility for omitted inactive Marqo string fields."""

import copy

import pytest

from src.rag.provenance import (
    PROVENANCE_FIELDS,
    ProvenanceError,
    flatten,
    identity,
    passage_source,
)

REFERENCE = {"dataSourceId": "synthetic-source", "index": "synthetic-concrete", "documentId": "synthetic-document"}
UPLOAD = {"uploadId": "synthetic-upload", "documentId": "synthetic-document"}
INACTIVE = {
    "server": ("uploadid", "uploaddocumentid"),
    "upload": ("datasourceid", "sourceindex", "sourcedocumentid"),
    "unbound": ("datasourceid", "sourceindex", "uploadid", "uploaddocumentid"),
}
ACTIVE_CASES = [(kind, field) for kind in INACTIVE for field in PROVENANCE_FIELDS if field not in INACTIVE[kind]]
INACTIVE_CASES = [(kind, field) for kind in INACTIVE for field in INACTIVE[kind]]


def variant(kind):
    if kind == "server":
        binding = {"kind": "server", "dataSourceId": REFERENCE["dataSourceId"], "index": "synthetic-alias"}
        return flatten({"reference": REFERENCE}, binding), binding, {"reference": REFERENCE}
    if kind == "upload":
        binding = {"kind": "zip", "uploadId": UPLOAD["uploadId"]}
        return flatten({"upload_reference": UPLOAD}, binding), binding, {"uploadReference": UPLOAD}
    return flatten({"doc_index": 0}, None), None, {}


def omitted_variant(kind):
    metadata, binding, expected = variant(kind)
    for field in INACTIVE[kind]:
        assert metadata.pop(field) == ""
    return metadata, binding, expected


@pytest.mark.parametrize("kind", INACTIVE)
@pytest.mark.parametrize("omission", ["none", "one", "all"])
def test_only_absent_inactive_fields_are_accepted_without_mutation(kind, omission):
    metadata, binding, expected = variant(kind)
    fields = () if omission == "none" else INACTIVE[kind][:1] if omission == "one" else INACTIVE[kind]
    for field in fields:
        del metadata[field]
    metadata["text"] = "Synthetic retrieved passage"
    metadata["_highlights"] = [{"text": "Synthetic"}]
    before = copy.deepcopy(metadata)
    assert passage_source(metadata, binding) == expected
    assert passage_source(metadata, binding) == expected  # Repeated stages need no caller mutation.
    assert metadata == before
    if kind == "server":
        assert passage_source(metadata, binding, {identity(REFERENCE)}) == expected


@pytest.mark.parametrize("kind,field", INACTIVE_CASES)
@pytest.mark.parametrize("value", [None, False, [], "conflicting-identity", " "])
def test_explicit_invalid_or_nonempty_inactive_fields_still_reject(kind, field, value):
    metadata, binding, _ = omitted_variant(kind)
    metadata[field] = value
    before = copy.deepcopy(metadata)
    with pytest.raises(ProvenanceError):
        passage_source(metadata, binding)
    assert metadata == before


@pytest.mark.parametrize("kind,field", ACTIVE_CASES)
@pytest.mark.parametrize("mode", ["missing", "null", "blank", "wrong_type"])
def test_active_fields_are_never_defaulted_or_repaired(kind, field, mode):
    metadata, binding, _ = omitted_variant(kind)
    if mode == "missing":
        del metadata[field]
    else:
        metadata[field] = {"null": None, "blank": "", "wrong_type": 0}[mode]
    before = copy.deepcopy(metadata)
    with pytest.raises(ProvenanceError):
        passage_source(metadata, binding)
    assert metadata == before


@pytest.mark.parametrize("kind", [None, "", "unknown", " server ", 0, False, [], {}])
def test_invalid_kind_has_no_default_variant(kind):
    metadata, binding, _ = omitted_variant("server")
    metadata["sourcekind"] = kind
    with pytest.raises(ProvenanceError):
        passage_source(metadata, binding)


@pytest.mark.parametrize("kind", INACTIVE)
def test_omission_does_not_allow_forged_stored_source_keys(kind):
    metadata, binding, _ = omitted_variant(kind)
    metadata["sourcekey"] = "0" * 64
    with pytest.raises(ProvenanceError, match="key conflict"):
        passage_source(metadata, binding)


@pytest.mark.parametrize("kind", ["server", "upload"])
def test_omission_does_not_relax_persisted_binding(kind):
    metadata, binding, _ = omitted_variant(kind)
    binding = {**binding, "dataSourceId" if kind == "server" else "uploadId": "different-synthetic-binding"}
    with pytest.raises(ProvenanceError):
        passage_source(metadata, binding)
    with pytest.raises(ProvenanceError):
        passage_source(metadata, None)


@pytest.mark.parametrize("kind", INACTIVE)
def test_restricted_allowlist_is_still_exact_and_server_only(kind):
    metadata, binding, _ = omitted_variant(kind)
    other = {identity({**REFERENCE, "documentId": "other-synthetic-document"})}
    with pytest.raises(ProvenanceError, match="outside the exact"):
        passage_source(metadata, binding, other)
    with pytest.raises(ProvenanceError, match="outside the exact"):
        passage_source(metadata, binding, set())


@pytest.mark.parametrize("value", ["-1", "00", "0.0", " 0 ", " "])
def test_unbound_document_index_remains_active_and_canonical(value):
    metadata, binding, _ = omitted_variant("unbound")
    metadata["sourcedocumentid"] = value
    with pytest.raises(ProvenanceError):
        passage_source(metadata, binding)
