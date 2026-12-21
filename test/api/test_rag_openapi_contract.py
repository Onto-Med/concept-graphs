"""Focused offline contract assertions; not a full OAS generator/validator smoke test."""

from pathlib import Path

import yaml


class UniqueKeysLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node, deep=False):
    pairs = loader.construct_pairs(node, deep=deep)
    result = {}
    for key, value in pairs:
        assert key not in result, f"Duplicate schema key: {key}"
        result[key] = value
    return result


UniqueKeysLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def test_rag_contract_and_local_references():
    api = yaml.load(Path("api/concept-graphs-api.yml").read_text(), Loader=UniqueKeysLoader)

    def references(value):
        if isinstance(value, dict):
            if "$ref" in value:
                ref = value["$ref"]
                assert ref.startswith("#/")
                target = api
                for key in ref[2:].split("/"):
                    target = target[key.replace("~1", "/").replace("~0", "~")]
            for item in value.values():
                references(item)
        elif isinstance(value, list):
            for item in value:
                references(item)

    references(api)
    schemas = api["components"]["schemas"]
    assert schemas["RAGFilter"]["additionalProperties"] is False
    assert schemas["RAGFilter"]["required"] == ["scope"]
    assert set(schemas["RAGFilter"]["properties"]) == {"scope", "documentReferences"}
    assert set(schemas["RAGAnswer"]["required"]) == {"answer", "scope", "retrievalOutcome", "citations"}
    assert "info" not in schemas["RAGAnswer"]["properties"]
    assert schemas["RAGCitation"]["required"] == ["id"]
    assert schemas["RAGStatus"]["required"] == ["supportsExactDocumentScope"]
    route = api["paths"]["/rag/question"]
    assert route["post"]["requestBody"]["required"] is True
    for method in ("get", "post"):
        assert set(route[method]["responses"]) == {"200", "400", "404", "409", "413", "500"}
        assert route[method]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/RAGAnswer")
    assert api["paths"]["/status/rag"]["get"]["responses"]["404"]["content"]["application/json"]["schema"]["$ref"].endswith("/RAGStatus")
