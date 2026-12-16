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
          frame 4: the keys, three u32 big-endian each: KV cache group id,
                   start token, end token; the key's hash is the one ending
                   at its end token
        Response: [RESP_OK] followed by one byte per key (1 present, 0 not),
                  or [RESP_ERR]

      msg_type == MATCH_MSG: the deepest snapshot of a request that the
          prefix index can resume, leased for its load.
          frame 1: top (u32 big-endian), the deepest position to match
          frame 2: hash_len (u16 big-endian)
          frame 3: the request's block hashes, concatenated (rank 0 reads
                   those up to `top`)
        Response: [RESP_OK] followed by the position (u32 big-endian; 0 for
                  none), [RESP_OFF] once rank 0's prefix index is off, or
                  [RESP_ERR]

      msg_type == RESET_MSG:
          (no payload frames)
        Response: [RESP_OK] or [RESP_ERR]

The first frame of every request is a named bytes tag (not a numeric
sentinel that aliases the data field) so the protocol stays
self-describing and extensible: adding new admin commands requires
only a new tag and a new dispatch branch.

Mirrors the named-tag convention used by the NIXL connector (see
`vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py`).
"""

from collections.abc import Sequence

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.store.interface import KVKey

# Request message-type tags. Frame 0 of every request.
PRESENCE_MSG: bytes = b"presence"
MATCH_MSG: bytes = b"match"
RESET_MSG: bytes = b"reset"

# Presence modes: a lookup that leases what it finds, a probe that leases
# nothing, and a lease of keys about to be loaded.
LOOKUP_MODE: bytes = b"lookup"
PROBE_MODE: bytes = b"probe"
LEASE_MODE: bytes = b"lease"
PRESENCE_MODES = (LOOKUP_MODE, PROBE_MODE, LEASE_MODE)

# Single-byte response status codes.
RESP_OK: bytes = b"\x01"
RESP_ERR: bytes = b"\x00"
RESP_OFF: bytes = b"\x02"

# The match answer of a rank 0 whose prefix index is off.
INDEX_OFF = -1

_KEY_DTYPE = np.dtype(">u4")


def encode_keys(keys: Sequence[KVKey]) -> bytes:
    return np.array(
        [(key.group_id, key.start, key.end) for key in keys], dtype=_KEY_DTYPE
    ).tobytes()


def decode_keys(payload: bytes | memoryview) -> np.ndarray:
    """The (group id, start, end) rows of `encode_keys`."""
    return np.frombuffer(payload, dtype=_KEY_DTYPE).reshape(-1, 3)


def encode_presence(present: Sequence[bool]) -> bytes:
    return RESP_OK + bytes(present)


def decode_presence(payload: bytes, num_keys: int) -> list[bool]:
    if len(payload) != 1 + num_keys or payload[:1] != RESP_OK:
        raise ValueError("Invalid Mooncake presence response")
    return [bool(b) for b in payload[1:]]


def encode_match(position: int | None) -> bytes:
    """A match reply: the snapshot position, or RESP_OFF for None."""
    return RESP_OFF if position is None else RESP_OK + position.to_bytes(4, "big")


def decode_match(payload: bytes) -> int:
    """The position of a match reply, or INDEX_OFF."""
    if payload == RESP_OFF:
        return INDEX_OFF
    if len(payload) != 5 or payload[:1] != RESP_OK:
        raise ValueError("Invalid Mooncake match response")
    return int.from_bytes(payload[1:], "big")
