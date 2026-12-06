# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A request's content as packed int32 keys, the one form every side of the
session cache compares: the engine's snapshot index (checking candidates),
the store (publishing states) and the maintainer's tree (matching).

Plain Python: the maintainer imports it and must start without torch."""

from __future__ import annotations

import hashlib
from array import array
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.request import Request

# Candidates a binding carries, longest first.
MAX_CANDIDATES = 4
_ITEMSIZE = 4


def pack_tokens(tokens: Sequence[int]) -> bytes:
    return array("i", tokens).tobytes()


_MASK64 = (1 << 64) - 1


def _item_key(identifier: str) -> int:
    return int.from_bytes(hashlib.blake2b(identifier.encode(), digest_size=8).digest())


def _position_key(item: int, offset: int) -> int:
    """A 31-bit key for one position of an item, mixed (splitmix64) from the
    item's 64-bit content hash and the offset: positions collide
    independently, so two items match whole only if every key agrees."""
    z = (item + (offset + 1) * 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return -1 - ((z ^ (z >> 31)) & 0x7FFFFFFF)


def pack_request_tokens(request: Request, start: int, end: int) -> bytes:
    """Pack positions `[start, end)` of a request's content. Inside a
    multimodal item, the placeholder token is replaced by a key of the item's
    content and the offset in it, and a prompt-embedding row by a key of the
    row, in the negative range no token id uses, so two prompts match only as
    far as their tokens, media and embeddings agree."""
    buffer = request._all_token_ids
    if isinstance(buffer, array) and buffer.itemsize == _ITEMSIZE:
        # A TokenBuffer: copy the ids as raw bytes, no Python ints.
        with memoryview(buffer) as view:
            if not request.mm_features and request.prompt_embeds is None:
                return view[start:end].tobytes()
            keys = array("i", view[start:end].tobytes())
    else:
        keys = array("i", request.all_token_ids[start:end])
    embeds = request.prompt_embeds
    if embeds is not None:
        from vllm.v1.utils import tensor_data

        is_token = request.prompt_is_token_ids
        for pos in range(start, min(end, len(embeds))):
            if is_token is None or not is_token[pos]:
                digest = hashlib.blake2b(
                    tensor_data(embeds[pos]), digest_size=4
                ).digest()
                keys[pos - start] = -1 - (int.from_bytes(digest) & 0x7FFFFFFF)
    for feature in request.mm_features:
        offset, length = feature.mm_position.offset, feature.mm_position.length
        lo, hi = max(offset, start), min(offset + length, end)
        if lo < hi:
            item = _item_key(feature.identifier)
            for pos in range(lo, hi):
                keys[pos - start] = _position_key(item, pos - offset)
    return keys.tobytes()


def cut_to_item_start(request: Request, length: int) -> int:
    """Resume points never fall inside a multimodal item: the item is then
    recomputed whole, and a key collision can never reuse part of one. A match
    ending on a prompt-embedding row gives that row up, so a row is reused only
    when the row after it matched as well."""
    embeds = request.prompt_embeds
    if embeds is not None and 0 < length <= len(embeds):
        is_token = request.prompt_is_token_ids
        if is_token is None or not is_token[length - 1]:
            return length - 1
    for feature in request.mm_features:
        offset = feature.mm_position.offset
        if offset < length < offset + feature.mm_position.length:
            return offset
    return length
