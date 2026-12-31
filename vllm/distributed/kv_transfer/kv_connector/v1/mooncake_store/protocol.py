# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire-format constants for the LookupKey ZMQ admin channel.

This is the single source of truth shared by `LookupKeyClient` and
`LookupKeyServer` on the scheduler<->worker rank-0 admin channel.

Wire format (REQ/REP over IPC):

    Request: [msg_type: bytes] [payload_frames...]

      msg_type == PRESENCE_MSG: which store keys exist in every rank namespace.
          frame 1: mode, one of PRESENCE_MODES
          frame 2: hash_len (u16 big-endian) — byte length of each block hash
          frame 3: the request's block hashes, concatenated
          frame 4: the keys, msgpack: per KV cache group, its id, block
                   size and the tokens its keys end at, in increasing order
                   (`KVKeys`); a key holds its block up to its end and its
                   hash is the one ending there. Then the start, stop and
                   step of the possible hit lengths, and the local hit
        Response: [RESP_OK] followed by one byte per key (1 present, 0 not),
                  or [RESP_ERR]

      msg_type == STORED_PREFIX_MSG: how much of a prompt the store can resume
      from, for a router. Leases nothing
          frame 1: hash_len, as above
          frame 2: the prompt's block hashes, concatenated
        Response: [RESP_OK] followed by the number of leading hashes covered
                  and the engine's hash block size (u32 big-endian each), or
                  [RESP_ERR]

      msg_type == RESET_MSG:
          (no payload frames)
        Response: [RESP_OK] or [RESP_ERR]

      msg_type == SNAPSHOTS_MSG: whether worker rank 0 uses prefix snapshots.
          (no payload frames)
        Response: [RESP_OK] if it does, else [RESP_ERR]

The first frame of every request is a named bytes tag (not a numeric
sentinel that aliases the data field) so the protocol stays
self-describing and extensible: adding new admin commands requires
only a new tag and a new dispatch branch.

Mirrors the named-tag convention used by the NIXL connector (see
`vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py`).
"""

import struct
from collections.abc import Sequence

import msgspec

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKeys,
    LookupResult,
)
from vllm.v1.core.kv_cache_utils import BlockHash

# Request message-type tags. Frame 0 of every request.
PRESENCE_MSG: bytes = b"presence"
STORED_PREFIX_MSG: bytes = b"stored_prefix"
RESET_MSG: bytes = b"reset"
SNAPSHOTS_MSG: bytes = b"snapshots"

# Presence modes: a lookup that leases what it finds, a probe that leases
# nothing, and a lease of keys about to be loaded.
LOOKUP_MODE: bytes = b"lookup"
PROBE_MODE: bytes = b"probe"
LEASE_MODE: bytes = b"lease"
PRESENCE_MODES = (LOOKUP_MODE, PROBE_MODE, LEASE_MODE)

# Single-byte response status codes.
RESP_OK: bytes = b"\x01"
RESP_ERR: bytes = b"\x00"

# Per KV cache group: its id, block size and the tokens its keys end at. Then the
# start, stop and step of the hit lengths, and the local hit.
_KEYS_DECODER = msgspec.msgpack.Decoder(
    tuple[list[tuple[int, int, list[int]]], tuple[int, int, int], int]
)

# Per key, the answer for a key the store lacks and for one it holds.
_PRESENCE = (LookupResult.MISS, LookupResult.HIT)


def encode_keys(keys: KVKeys) -> bytes:
    """`keys` without their hashes, which travel in their own frame."""
    lengths = keys.hit_lengths
    return msgspec.msgpack.encode(
        (
            list(zip(keys.group_ids, keys.block_sizes, keys.ends)),
            (lengths.start, lengths.stop, lengths.step),
            keys.num_local_tokens,
        )
    )


def decode_keys(
    payload: bytes | memoryview,
    block_hashes: Sequence[BlockHash],
    hash_block_size: int,
) -> KVKeys:
    """The keys `encode_keys` encoded, over the request's `block_hashes`."""
    groups, hit_lengths, num_local_tokens = _KEYS_DECODER.decode(payload)
    return KVKeys(
        tuple(group_id for group_id, _, _ in groups),
        tuple(block_size for _, block_size, _ in groups),
        tuple(ends for _, _, ends in groups),
        block_hashes,
        hash_block_size,
        range(*hit_lengths),
        num_local_tokens,
    )


def encode_presence(present: Sequence[bool]) -> bytes:
    return RESP_OK + bytes(present)


def decode_presence(payload: bytes, num_keys: int) -> list[LookupResult]:
    """Per key, whether the store holds it."""
    if len(payload) != 1 + num_keys or payload[:1] != RESP_OK:
        raise ValueError("Invalid Mooncake presence response")
    return list(map(_PRESENCE.__getitem__, payload[1:]))


def encode_stored_prefix(num_blocks: int, hash_block_size: int) -> bytes:
    return RESP_OK + struct.pack(">II", num_blocks, hash_block_size)


def decode_stored_prefix(payload: bytes) -> tuple[int, int] | None:
    """The number of blocks and the hash block size."""
    return struct.unpack(">II", payload[1:]) if payload != RESP_ERR else None
