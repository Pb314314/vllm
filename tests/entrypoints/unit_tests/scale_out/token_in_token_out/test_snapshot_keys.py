# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`GET /inference/v1/snapshot/keys`: one change log per engine, so `since`
names a version per DP rank."""

from argparse import Namespace

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from vllm.entrypoints.scale_out.token_in_token_out.api_router import (
    _parse_since,
    attach_router,
)
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.serve.middleware.authenticate import AuthenticationMiddleware
from vllm.exceptions import VLLMValidationError
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.snapshot_keys import SnapshotKeys

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("since", "versions"),
    [(None, {}), ("0:7", {0: 7}), ("0:7,2:-1", {0: 7, 2: -1})],
)
def test_since_names_a_version_per_rank(since, versions):
    assert _parse_since(since) == versions


@pytest.mark.parametrize("since", ["7", "0:x", "0:1:2", f"0:{2**63}"])
def test_rejects_a_since_without_ranks_or_out_of_range(since):
    """A bare version would be read against every engine's own counter, and an
    out-of-range one cannot be sent to the engines."""
    with pytest.raises(VLLMValidationError):
        _parse_since(since)


class _Engines:
    """DP engines as `AsyncMPClient.get_snapshot_keys_async` asks them: each
    from the version `since` gives for its rank, -1 (everything) otherwise."""

    def __init__(self, logs: dict[int, SnapshotKeys | None]):
        self.logs = logs

    async def get_snapshot_keys(self, since: dict[int, int]):
        return {
            rank: None if log is None else log.since(since.get(rank, -1))
            for rank, log in self.logs.items()
        }


def _client(logs: dict[int, SnapshotKeys | None]) -> TestClient:
    app = FastAPI()
    app.state.engine_client = _Engines(logs)
    app.state.args = Namespace(tokens_only=False, log_error_stack=False)
    app.add_middleware(AuthenticationMiddleware, tokens=["token"])
    init_exception_handler(app)
    attach_router(app)
    return TestClient(app)


def test_keys_route_is_behind_the_api_key_and_answers_per_rank():
    log = SnapshotKeys(max_changes=64)
    log.add(BlockHash(b"\x01" * 32))
    seen = log.version
    log.add(BlockHash(b"\x02" * 32))
    client = _client({0: log, 1: None})
    url = f"/inference/v1/snapshot/keys?since=0:{seen}"
    assert client.get(url).status_code == 401
    assert client.get(url, headers={"Authorization": "Bearer x"}).status_code == 401
    resp = client.get(url, headers={"Authorization": "Bearer token"})
    assert resp.status_code == 200
    assert resp.json() == {
        "0": {
            "version": log.version,
            "full": False,
            "added": [(b"\x02" * 32).hex()],
            "removed": [],
        },
        "1": None,
    }


def test_keys_route_is_not_found_without_a_producer():
    resp = _client({0: None}).get(
        "/inference/v1/snapshot/keys", headers={"Authorization": "Bearer token"}
    )
    assert resp.status_code == 404
