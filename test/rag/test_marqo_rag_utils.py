import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from src.rag import marqo_rag_utils as utils
from src.rag.marqo_rag_utils import extract_text_from_highlights


@pytest.fixture(autouse=True)
def synthetic_tokenizer(monkeypatch):
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", model_max_length=512)
    monkeypatch.setattr(utils, "_cached_tokenizers", {
        lang: {name: tokenizer} for lang, name in utils._default_tokenizers_by_lang.items()
    })

    def no_pretrained_access(*args, **kwargs):
        raise AssertionError("Synthetic tests must not load pretrained tokenizer files")

    monkeypatch.setattr(utils.GPT2TokenizerFast, "from_pretrained", no_pretrained_access)
    return tokenizer


def count_tokens(tokenizer, text):
    # Independent counting oracle: the wrapper leaves truncation configured on
    # its backend, so clone/reset that state rather than accidentally undercount.
    backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    backend.no_truncation()
    backend.no_padding()
    return len(backend.encode(text, add_special_tokens=False).ids)


def test_extract_text_from_highlights_adds_snippet_offsets_and_metadata():
    highlights, texts, metadata = extract_text_from_highlights(
        [
            {
                "text": "Alpha beta inflammation gamma.",
                "doc_id": "doc-1",
                "doc_name": "doc.txt",
                "chunk_index": 2,
                "chunk_start": 100,
                "chunk_end": 130,
                "_highlights": [{"text": "inflammation"}],
                "_score": 0.9,
            }
        ],
        truncate=False,
    )

    assert highlights == ["inflammation"]
    assert texts == ["Alpha beta inflammation gamma."]
    assert metadata == [
        {
            "doc_id": "doc-1",
            "doc_name": "doc.txt",
            "chunk_index": 2,
            "chunk_start": 100,
            "chunk_end": 130,
            "retrieved_snippet": "Alpha beta inflammation gamma.",
            "retrieved_snippet_start": 0,
            "retrieved_snippet_end": 30,
            "highlight": "inflammation",
            "highlight_field": "text",
            "highlight_start": 11,
            "highlight_end": 23,
            "offset_unit": "retrieved_snippet_char",
            "document_highlight_start": 111,
            "document_highlight_end": 123,
            "document_offset_unit": "document_char",
            "retrieved_snippet_index": 0,
        }
    ]


def test_extract_text_from_highlights_uses_raw_chunk_offsets_before_display_truncation():
    highlights, texts, metadata = extract_text_from_highlights(
        [
            {
                "text": "Alpha   beta inflammation gamma.",
                "doc_id": "doc-1",
                "chunk_start": 100,
                "_highlights": [{"text": "inflammation"}],
            }
        ],
        truncate=True,
    )

    assert highlights == ["inflammation"]
    assert texts == ["Alpha   beta inflammation gamma."]
    assert metadata[0]["highlight_start"] == 13
    assert metadata[0]["document_highlight_start"] == 113
    assert metadata[0]["document_highlight_end"] == 125


def test_extract_text_from_highlights_handles_empty_highlights():
    highlights, texts, metadata = extract_text_from_highlights(
        [
            {
                "text": "Alpha beta inflammation gamma.",
                "doc_id": "doc-1",
                "chunk_start": 100,
                "_highlights": [],
            }
        ],
        truncate=False,
    )

    assert highlights == [""]
    assert texts == ["Alpha beta inflammation gamma."]
    assert metadata[0]["highlight"] == ""
    assert metadata[0]["highlight_field"] == "text"
    assert metadata[0]["highlight_start"] is None
    assert metadata[0]["highlight_end"] is None
    assert metadata[0]["document_highlight_start"] is None
    assert metadata[0]["document_highlight_end"] is None


@pytest.mark.parametrize("highlight", [None, "", "absent highlight", "WORD20"])
def test_missing_or_unmatched_highlight_always_has_bounded_prefix(synthetic_tokenizer, highlight):
    text = "\n  " + "  ".join(f"word{i}" for i in range(854)) + "\n"
    snippet, start, end = utils.truncate_text_with_offsets(text, 7, highlight)
    assert snippet == text[start:end]
    assert count_tokens(synthetic_tokenizer, snippet) <= 7
    assert snippet.startswith("word0") and snippet.endswith("word6")
    assert snippet != text
    assert utils.truncate_text(text, 7, highlight) == snippet


@pytest.mark.parametrize("limit", [1, 2, 5, 6, 150])
@pytest.mark.parametrize("highlight_index", [0, 40, 853])
def test_exact_highlight_is_centered_or_edge_clamped_with_accurate_offsets(synthetic_tokenizer, limit, highlight_index):
    text = "\n  " + " \t ".join(f"word{i}" for i in range(854)) + "  "
    highlight = f"word{highlight_index}"
    snippet, start, end = utils.truncate_text_with_offsets(text, limit, highlight)
    assert snippet == text[start:end]
    assert count_tokens(synthetic_tokenizer, snippet) <= limit
    assert highlight in snippet
    local = utils.find_highlight_index_in_text(snippet, highlight)
    original = utils.find_highlight_index_in_text(text, highlight)
    assert (start + local[0], start + local[1]) == original


@pytest.mark.parametrize("text", ["", "   \n\t ", "  Alpha\t beta\n "])
def test_short_or_empty_text_is_preserved_exactly(synthetic_tokenizer, text):
    assert utils.truncate_text_with_offsets(text, 10, "unmatched") == (text, 0, len(text))
    assert utils.find_highlight_index_in_text(text, "") is None


@pytest.mark.parametrize("method", ["start", "end", "center", "offset"])
@pytest.mark.parametrize("offset", [0, 5, 6, 100000])
def test_token_window_modes_handle_whitespace_and_right_boundaries(synthetic_tokenizer, method, offset):
    text = "first    second third fourth fifth sixth seventh eighth"
    offset = min(offset, len(text))
    left, right = utils.get_token_indices(text, 3, method=method, offset=offset)
    start, end = min(left), max(right)
    assert 0 <= start <= end <= len(text)
    assert count_tokens(synthetic_tokenizer, text[start:end]) == 3
    if method == "start":
        assert text[start:end] == "first    second third"
    elif method == "end":
        assert text[start:end] == "sixth seventh eighth"


def test_long_text_uses_bounded_overflow_encodings_without_encoder_calls(synthetic_tokenizer, caplog):
    synthetic_tokenizer.model_max_length = 8
    recorded_window_lengths = []

    class TokenizerOnly:
        model_max_length = 8

        def __call__(self, text, **kwargs):
            assert kwargs["truncation"] is True
            assert kwargs["return_overflowing_tokens"] is True
            assert kwargs["add_special_tokens"] is False
            assert kwargs["max_length"] <= self.model_max_length
            result = synthetic_tokenizer(text, **kwargs)
            recorded_window_lengths.extend(map(len, result["input_ids"]))
            return result

    text = " ".join(f"word{i}" for i in range(854))
    assert count_tokens(synthetic_tokenizer, text) == 854
    left, right = utils.get_token_indices(text, 150, method="offset", offset=len(text), tokenizer=TokenizerOnly())
    snippet = text[min(left):max(right)]
    assert "word853" in snippet
    assert count_tokens(synthetic_tokenizer, snippet) == 150
    assert recorded_window_lengths and max(recorded_window_lengths) <= 8
    assert "sequence length is longer" not in caplog.text


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 7])
def test_unicode_byte_token_boundaries_cannot_overrun_snippet_budget(monkeypatch, limit):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {character: index for index, character in enumerate(alphabet)}
    vocab["[UNK]"] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", model_max_length=8)
    monkeypatch.setattr(utils, "_cached_tokenizers", {"en": {"gpt2": tokenizer}})
    text = "a😀b é漢字 e\u0301 last"
    for highlight in (None, "😀", "漢字", "absent"):
        snippet, start, end = utils.truncate_text_with_offsets(text, limit, highlight)
        assert snippet == text[start:end]
        assert 0 <= start <= end <= len(text)
        assert count_tokens(tokenizer, snippet) <= limit
    # An indivisible code point can require more tokens than a tiny budget.
    if limit < count_tokens(tokenizer, "😀"):
        assert utils.truncate_text_with_offsets("😀", limit) == ("", 0, 0)


def test_extraction_truncates_unmatched_highlight_without_fabricated_offsets(synthetic_tokenizer):
    text = " ".join(f"word{i}" for i in range(854))
    source_fields = {"sourcekind": "server", "sourcekey": "synthetic-key", "sourcedocumentid": "synthetic-id"}
    highlights, snippets, metadata = extract_text_from_highlights([
        {"text": text, "chunk_start": 100, "_highlights": [{"text": "not an exact match"}], **source_fields}
    ], token_limit=7)
    assert highlights == ["not an exact match"]
    assert count_tokens(synthetic_tokenizer, snippets[0]) <= 7
    meta = metadata[0]
    assert snippets[0] == text[meta["retrieved_snippet_start"]:meta["retrieved_snippet_end"]]
    assert meta["highlight_start"] is None and meta["highlight_end"] is None
    assert meta["document_highlight_start"] is None and meta["document_highlight_end"] is None
    assert all(meta[key] == value for key, value in source_fields.items())


def test_extraction_found_highlight_has_exact_snippet_and_chunk_offsets(synthetic_tokenizer):
    text = "\n " + "  ".join(f"word{i}" for i in range(854))
    highlight = "word853"
    _, snippets, metadata = extract_text_from_highlights([
        {"text": text, "chunk_start": 100, "_highlights": [{"text": highlight}]}
    ], token_limit=5)
    meta = metadata[0]
    assert count_tokens(synthetic_tokenizer, snippets[0]) <= 5
    assert snippets[0][meta["highlight_start"]:meta["highlight_end"]] == highlight
    assert meta["retrieved_snippet_start"] + meta["highlight_start"] == text.index(highlight)
    assert meta["document_highlight_start"] == 100 + text.index(highlight)
    assert meta["document_highlight_end"] == 100 + text.index(highlight) + len(highlight)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "7"])
def test_invalid_token_budgets_are_rejected(limit):
    with pytest.raises(ValueError):
        utils.truncate_text_with_offsets("text", limit, "unmatched")
