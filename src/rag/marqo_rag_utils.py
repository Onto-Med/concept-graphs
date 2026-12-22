# All functions in here were taken from the Marqo sources
# https://github.com/marqo-ai/marqo
# Some were slightly modified to work better with concept-graphs implementation
import dataclasses
import logging
from typing import Literal

from transformers import GPT2TokenizerFast

_method_literal = Literal["start", "end", "center", "offset"]
_cached_tokenizers = dict()
_default_tokenizers_by_lang = {"en": "gpt2", "de": "dbmdz/german-gpt2"}


@dataclasses.dataclass
class ResultsFields:
    hits: str = "hits"
    highlights: str = "_highlights"


def _lies_between(offset_tuple, offset):
    """
    given a tuple of ints, determine if offset lies between them
    """
    return offset_tuple[0] <= offset < offset_tuple[1]


def _find_end_character_mapping(offset_mapping, offset):
    """assumes sorted offset_mapping. unless this was modified
    this will be the default from the tokenizer
    """
    # if the max length is bigger we just return the last index
    if offset >= max(offset_mapping[-1]):
        return [offset_mapping[-1]]
    return [ind for ind in offset_mapping if _lies_between(ind, offset)]


def find_highlight_index_in_text(text, highlight):
    """
    return start and end character indices for the sub-string (highlight)
    """
    if not highlight or highlight not in text:
        return None

    # returns left right
    left_ind = text.index(highlight)
    right_ind = left_ind + len(highlight)

    return left_ind, right_ind


def truncate_text(text, token_limit, highlight=None, lang: str = "en"):
    """
    truncates text to a token limit centered on the highlight text
    """
    return truncate_text_with_offsets(text, token_limit, highlight, lang)[0]


def truncate_text_with_offsets(text, token_limit, highlight=None, lang: str = "en"):
    """Truncate text and return ``(snippet, start, end)`` within the input text."""
    method: _method_literal = "start"
    center_ind = 0
    if highlight:
        inds = find_highlight_index_in_text(text, highlight)
        if inds is None:
            logging.warning(
                "Highlight is not an exact text match; using a token-bounded prefix."
            )
        else:
            method = "offset"
            center_ind = (inds[0] + inds[1]) // 2

    ind_left, ind_right = get_token_indices(
        text, token_limit, method=method, offset=center_ind, lang=lang
    )
    snippet_start = min(ind_left)
    snippet_end = max(ind_right)
    trunc_text = text[snippet_start:snippet_end]

    return trunc_text, snippet_start, snippet_end


def get_token_indices(
    text: str,
    token_limit: int,
    method: _method_literal = "start",
    tokenizer=None,
    offset: int = None,
    lang: str = "en",
):
    """Return boundary pairs for an original-text slice within the token budget."""
    if type(token_limit) is not int or token_limit <= 0:
        raise ValueError("token_limit must be a positive integer")
    if method not in ("start", "end", "center", "offset"):
        raise ValueError("Invalid token-window method")
    if method == "offset" and (type(offset) is not int or not 0 <= offset <= len(text)):
        raise ValueError("Token-window offset must be within the text")
    if not text:
        return (0, 0), (0, 0)

    default_tokenizer = _default_tokenizers_by_lang.get(lang, "gpt2")

    if tokenizer is None:
        if default_tokenizer not in _cached_tokenizers.get(lang, {}):
            tokenizer = GPT2TokenizerFast.from_pretrained(default_tokenizer)
            _cached_tokenizers[lang] = {}
            _cached_tokenizers[lang][default_tokenizer] = tokenizer
        else:
            tokenizer = _cached_tokenizers[lang][default_tokenizer]

    # Offset extraction only: no encoder/model is called here. Overflow windows
    # retain the full passage's character coordinates without creating an
    # overlong model-input encoding or discarding a highlight near its end.
    window_limit = token_limit
    model_limit = getattr(tokenizer, "model_max_length", None)
    if type(model_limit) is int and model_limit > 0:
        window_limit = min(window_limit, model_limit)

    def offsets(value):
        encoded = tokenizer(
            value, return_offsets_mapping=True, add_special_tokens=False,
            truncation=True, max_length=window_limit,
            return_overflowing_tokens=True, padding=False,
        )
        return [span for window in encoded["offset_mapping"] for span in window]

    character_offsets = offsets(text)
    text_token_len = len(character_offsets)
    if text_token_len <= token_limit:
        return (0, 0), (len(text), len(text))

    center_token = text_token_len // 2
    if method == "offset":
        # A character offset can be whitespace between tokens: choose the next
        # token, or the final token at the right boundary, rather than inventing
        # a highlight match or indexing an empty mapping.
        center_token = next(
            (i for i, (_, end) in enumerate(character_offsets) if end > offset),
            text_token_len - 1,
        )

    for width in range(token_limit, 0, -1):
        if method == "start":
            left = 0
        elif method == "end":
            left = text_token_len - width
        else:
            left = max(0, min(center_token - width // 2, text_token_len - width))
        start = character_offsets[left][0]
        end = character_offsets[left + width - 1][1]
        # Unicode byte-level tokens can share a character span. Re-tokenize the
        # exact original substring so including a whole code point cannot make
        # the returned snippet exceed the budget; shrink if necessary.
        if len(offsets(text[start:end])) <= token_limit:
            return (start, start), (end, end)

    # A single character may itself require more tokens than the budget.
    return (start, start), (start, start)


def extract_text_from_highlights(
    res: list, token_limit: int = 256, truncate: bool = True, lang: str = "en"
):
    highlights = []
    texts = []
    metadata = []
    for ind, hit in enumerate(res):
        highlight_list = hit.get(ResultsFields.highlights) or []
        if highlight_list:
            highlight_key = list(highlight_list[0].keys())[0]
            highlight_text = list(highlight_list[0].values())[0]
        else:
            logging.warning(
                "RAG vector-store hit at index %s did not contain highlights; using text-field fallback (bounded when truncating).",
                ind,
            )
            highlight_key = "text" if "text" in hit else None
            if highlight_key is None:
                highlight_key = next(
                    (
                        key
                        for key, value in hit.items()
                        if not key.startswith("_") and isinstance(value, str)
                    ),
                    "text",
                )
            highlight_text = ""

        raw_text = hit.get(highlight_key, "")
        raw_highlight_text = highlight_text
        chunk_highlight_offsets = (
            find_highlight_index_in_text(raw_text, raw_highlight_text)
            if raw_highlight_text
            else None
        )

        snippet_start_in_chunk = 0
        snippet_end_in_chunk = len(raw_text)
        text = raw_text
        if truncate and raw_text:
            text, snippet_start_in_chunk, snippet_end_in_chunk = (
                truncate_text_with_offsets(
                    raw_text,
                    token_limit,
                    raw_highlight_text if raw_highlight_text else None,
                    lang,
                )
            )

        highlight_text = raw_highlight_text
        highlight_offsets = (
            find_highlight_index_in_text(text, highlight_text)
            if highlight_text
            else None
        )
        chunk_start = hit.get("chunk_start")
        hit_metadata = {
            k: hit.get(k)
            for k in hit.keys()
            if not k.startswith("_") and k != highlight_key
        }
        hit_metadata.update(
            {
                "retrieved_snippet": text,
                "retrieved_snippet_start": snippet_start_in_chunk,
                "retrieved_snippet_end": snippet_end_in_chunk,
                "highlight": highlight_text,
                "highlight_field": highlight_key,
                "highlight_start": None
                if highlight_offsets is None
                else highlight_offsets[0],
                "highlight_end": None
                if highlight_offsets is None
                else highlight_offsets[1],
                "offset_unit": "retrieved_snippet_char",
                "document_highlight_start": None
                if chunk_highlight_offsets is None or chunk_start is None
                else chunk_start + chunk_highlight_offsets[0],
                "document_highlight_end": None
                if chunk_highlight_offsets is None or chunk_start is None
                else chunk_start + chunk_highlight_offsets[1],
                "document_offset_unit": "document_char"
                if chunk_start is not None
                else None,
                "retrieved_snippet_index": ind,
            }
        )

        texts.append(text)
        highlights.append(highlight_text)
        metadata.append(hit_metadata)

    return highlights, texts, metadata
