# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference matcher: how much of a prompt each instance and the store hold.

A router that knows only token ids and the hash function can ask, per
request, how many prompt tokens each vLLM instance holds in HBM and how many
the Mooncake store holds:

- HBM: pull each instance's `GET /snapshot/keys` about once a second and keep
  its resumable snapshot ids (the block hashes at resumable positions). The
  hit is the deepest of the prompt's block hashes in that set.
- Store: send all the prompt's block hashes to the master's read-only
  `POST /api/v1/prefix_index/match`; it never leases, so lookups do not keep
  anything alive.

Compute the prompt's block hashes with
`vllm.entrypoints.scale_out.token_in_token_out.block_hashes.prompt_block_hashes`
from the `/v1/chat/completions/render` output and the `GET /snapshot/layout`
hash parameters. A hit at the full prompt length is not usable (the engine
computes at least one token), so the last hash of a block-aligned prompt is
left out.

This is a reference for router authors, not part of vLLM's serving path.
"""

from collections.abc import Sequence

import requests


class SnapshotKeys:
    """The resumable snapshot ids one vLLM server's engines hold in HBM.

    Args:
        url: The server's base URL, e.g. "http://10.0.0.1:8000".
        timeout: Seconds to wait for `/snapshot/keys`.

    """

    def __init__(self, url: str, timeout: float = 1.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.versions: dict[str, int] = {}
        self.keys: dict[str, set[str]] = {}

    def refresh(self) -> None:
        """Pull what changed since the last pull, per DP rank."""
        since = ",".join(f"{rank}:{v}" for rank, v in self.versions.items())
        response = requests.get(
            f"{self.url}/snapshot/keys",
            params={"since": since} if since else None,
            timeout=self.timeout,
        )
        response.raise_for_status()
        for rank, delta in response.json().items():
            if delta is None:
                continue
            keys = self.keys.setdefault(rank, set())
            if delta["full"]:
                keys.clear()
            keys.difference_update(delta["removed"])
            keys.update(delta["added"])
            self.versions[rank] = delta["version"]

    def hit_tokens(self, ids: Sequence[str], hash_block_size: int) -> dict[str, int]:
        """Tokens of the prompt each DP rank holds in HBM."""
        return {
            rank: next(
                (
                    (i + 1) * hash_block_size
                    for i in reversed(range(len(ids)))
                    if ids[i] in keys
                ),
                0,
            )
            for rank, keys in self.keys.items()
        }


def store_hit_tokens(
    master_url: str,
    index_name: str,
    ids: Sequence[str],
    hash_block_size: int,
    tenant_id: str = "default",
    timeout: float = 0.1,
) -> int:
    """Tokens of the prompt the Mooncake store holds; any error is a miss."""
    if not ids:
        return 0
    try:
        response = requests.post(
            f"{master_url.rstrip('/')}/api/v1/prefix_index/match",
            json={
                "tenant_id": tenant_id,
                "name": index_name,
                "ids": list(ids),
                "block_size": hash_block_size,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()["matched_tokens"]
    except (requests.RequestException, KeyError, ValueError):
        return 0


def match(
    block_hashes: Sequence[bytes],
    num_prompt_tokens: int,
    hash_block_size: int,
    instances: Sequence[SnapshotKeys],
    master_url: str | None = None,
    index_name: str | None = None,
) -> dict:
    """`{"hbm": {"<url>#<dp rank>": tokens}, "store": tokens}` for one prompt."""
    ids = [bytes(h).hex() for h in block_hashes]
    if num_prompt_tokens % hash_block_size == 0:
        ids = ids[: num_prompt_tokens // hash_block_size - 1]
    hbm = {
        f"{instance.url}#{rank}": tokens
        for instance in instances
        for rank, tokens in instance.hit_tokens(ids, hash_block_size).items()
    }
    store = (
        store_hit_tokens(master_url, index_name, ids, hash_block_size)
        if master_url and index_name
        else 0
    )
    return {"hbm": hbm, "store": store}
