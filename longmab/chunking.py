"""Sentence-aware long-document chunking and safe middle truncation."""

from __future__ import annotations

import re
from typing import Callable, List, Sequence, TypeVar

T = TypeVar("T")

DEFAULT_STOP_LIST = ["!", "。", "，", "！", "?", "？", ",", ".", ";"]


def chunk_docs(
    content: str,
    token_len_fn: Callable[[str], int],
    chunk_size: int = 1500,
    min_sentence: int = 2,
    overlap: int = 2,
    stop_list: Sequence[str] = DEFAULT_STOP_LIST,
) -> List[str]:
    """Split a long document into overlapping sentence-aware chunks.

    Preserves trailing text even when ``content`` does not end with a
    punctuation mark in ``stop_list``.
    """
    if not content:
        return [""]

    split_pattern = f"({'|'.join(map(re.escape, stop_list))})"
    raw_parts = re.split(split_pattern, content)

    if len(raw_parts) == 1:
        return raw_parts

    sentences = [
        raw_parts[i] + raw_parts[i + 1]
        for i in range(0, len(raw_parts) - 1, 2)
    ]
    if len(raw_parts) % 2 == 1 and raw_parts[-1]:
        sentences.append(raw_parts[-1])

    if not sentences:
        return [content]

    chunks: List[str] = []
    temp_text = ""
    sentence_overlap_len = 0
    start_index = 0

    for i, sentence in enumerate(sentences):
        temp_text += sentence
        is_last = i == len(sentences) - 1
        if token_len_fn(temp_text) >= chunk_size - sentence_overlap_len or is_last:
            if overlap > 0 and i + 1 > overlap:
                sentence_overlap_len = sum(
                    token_len_fn(sentences[j])
                    for j in range(i + 1 - overlap, i + 1)
                )
            if chunks and overlap > 0 and start_index > overlap:
                start_index -= overlap
            chunk_text = "".join(sentences[start_index : i + 1])
            if not chunks:
                chunks.append(chunk_text)
            elif is_last and (i - start_index + 1) < min_sentence:
                chunks[-1] += chunk_text
            else:
                chunks.append(chunk_text)
            temp_text = ""
            start_index = i + 1

    return chunks


def middle_truncate(tokens: Sequence[T], budget: int) -> List[T]:
    """Truncate a token sequence from the middle to fit within ``budget``.

    Safely handles ``budget <= 0`` (returns ``[]``) and ``budget == 1``
    (returns ``[tokens[0]]``), avoiding Python's ``tokens[-0:]`` full-slice bug.
    """
    if budget <= 0:
        return []
    token_list = list(tokens)
    if len(token_list) <= budget:
        return token_list
    if budget == 1:
        return token_list[:1]
    head = budget // 2
    tail = budget - head
    return token_list[:head] + token_list[-tail:]
