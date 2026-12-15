# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`GET /inference/v1/snapshot/keys`: one change log per engine, so `since`
names a version per DP rank."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Request

from vllm.entrypoints.scale_out.token_in_token_out.api_router import snapshot_keys
from vllm.exceptions import VLLMNotFoundError, VLLMValidationError

pytestmark = pytest.mark.cpu_test


def _request(keys: dict) -> Mock:
    request = Mock(spec=Request)
    request.app.state.engine_client = AsyncMock()
    request.app.state.engine_client.get_snapshot_keys.return_value = keys
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("since", "versions"), [(None, {}), ("0:7", {0: 7}), ("0:7,2:3", {0: 7, 2: 3})]
)
async def test_each_engine_is_asked_since_its_own_version(since, versions):
    delta = {"version": 9, "full": False, "added": ["ab"], "removed": []}
    request = _request({0: delta, 1: None})
    assert await snapshot_keys(request, since) == {"0": delta, "1": None}
    request.app.state.engine_client.get_snapshot_keys.assert_awaited_once_with(versions)


@pytest.mark.asyncio
@pytest.mark.parametrize("since", ["7", "0:x", f"0:{2**63}"])
async def test_rejects_a_since_without_ranks_or_out_of_range(since):
    """A bare version would be read against every engine's own counter, and an
    out-of-range one cannot reach the engines."""
    with pytest.raises(VLLMValidationError):
        await snapshot_keys(_request({0: None}), since)


@pytest.mark.asyncio
async def test_not_found_when_no_engine_has_snapshot_keys():
    with pytest.raises(VLLMNotFoundError):
        await snapshot_keys(_request({0: None}), None)
