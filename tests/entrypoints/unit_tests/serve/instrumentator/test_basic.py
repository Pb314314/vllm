# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Request

from vllm.v1.engine.exceptions import EngineDeadError, EngineUnhealthyError


@pytest.mark.asyncio
async def test_health_check_engine_dead_error():
    # Import the health function directly to test it in isolation
    from vllm.entrypoints.serve.instrumentator.health import health

    # Create a mock request that simulates what FastAPI would provide
    mock_request = Mock(spec=Request)
    mock_app_state = Mock()
    mock_engine_client = AsyncMock()
    mock_engine_client.check_health.side_effect = EngineDeadError()
    mock_app_state.engine_client = mock_engine_client
    mock_request.app.state = mock_app_state

    # Test the health function directly with our mocked request
    # This simulates what would happen if the engine dies
    response = await health(mock_request)

    # Assert that it returns 503 Service Unavailable
    assert response.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_body"),
    [
        (EngineDeadError(), {"status": "not_ready", "reason": "engine_dead"}),
        (
            EngineUnhealthyError(
                "timed out", reason="probe_timeout", engine_ranks=[1], timeout_s=20.0
            ),
            {
                "status": "not_ready",
                "reason": "probe_timeout",
                "message": "timed out",
                "engine_ranks": [1],
                "timeout_s": 20.0,
            },
        ),
    ],
)
async def test_health_generate_response(error, expected_body):
    from vllm.entrypoints.serve.instrumentator.health import health_generate

    mock_request = Mock(spec=Request)
    mock_engine_client = AsyncMock()
    mock_engine_client.check_health_generate.side_effect = error
    mock_request.app.state.engine_client = mock_engine_client

    response = await health_generate(mock_request, timeout_s=20.0)

    assert response.status_code == 503
    assert json.loads(response.body) == expected_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("since", "expected"),
    [(None, -1), ("7", 7), ("0:7,2:3", {0: 7, 2: 3})],
)
async def test_snapshot_keys_asks_each_engine_since_its_version(since, expected):
    """`since` is one version for every engine or `dp_rank:version,...`; the
    body keeps each engine's delta, null for an engine without snapshots."""
    from vllm.entrypoints.serve.instrumentator.basic import snapshot_keys

    delta = {"version": 9, "full": False, "added": ["ab"], "removed": []}
    mock_request = Mock(spec=Request)
    mock_engine_client = AsyncMock()
    mock_engine_client.get_snapshot_keys.return_value = {0: delta, 1: None}
    mock_request.app.state.engine_client = mock_engine_client

    assert await snapshot_keys(mock_request, since) == {"0": delta, "1": None}
    mock_engine_client.get_snapshot_keys.assert_awaited_once_with(expected)


@pytest.mark.asyncio
async def test_snapshot_keys_without_snapshots_or_with_a_bad_since():
    from vllm.entrypoints.serve.instrumentator.basic import snapshot_keys
    from vllm.exceptions import VLLMNotFoundError, VLLMValidationError

    mock_request = Mock(spec=Request)
    mock_engine_client = AsyncMock()
    mock_engine_client.get_snapshot_keys.return_value = {0: None}
    mock_request.app.state.engine_client = mock_engine_client

    with pytest.raises(VLLMNotFoundError):
        await snapshot_keys(mock_request, "3")
    with pytest.raises(VLLMValidationError):
        await snapshot_keys(mock_request, "0:x")
