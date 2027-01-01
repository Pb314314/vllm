# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from argparse import Namespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.scale_out.stored_prefix.api_router import router
from vllm.entrypoints.serve.exception_handling.register import (
    init_exception_handler,
)

PATH = "/inference/v1/stored_prefix"


def _ask(client, block_hashes: list[str]):
    app = FastAPI()
    init_exception_handler(app)
    app.include_router(router)
    app.state.args = Namespace(log_error_stack=False)
    app.state.stored_prefix_client = client
    http = TestClient(app, raise_server_exceptions=False)
    return http.post(PATH, json={"block_hashes": block_hashes})


@pytest.mark.parametrize("answer,status", [((3, 16), 200), ((0, 16), 200), (None, 503)])
def test_unknown_is_not_zero(answer, status):
    client = MagicMock(ask=AsyncMock(return_value=answer))
    response = _ask(client, ["00ff", "1234"])
    assert response.status_code == status
    if answer is None:
        assert "num_blocks" not in response.json()
    else:
        assert response.json() == {"num_blocks": answer[0], "hash_block_size": 16}
    client.ask.assert_awaited_once_with([b"\x00\xff", b"\x12\x34"])


@pytest.mark.parametrize(
    "block_hashes", [["00ff", "12"], ["00ff", "00  "], ["zz"], [""], [" "]]
)
def test_malformed_hashes(block_hashes):
    client = MagicMock(ask=AsyncMock(return_value=(0, 16)))
    assert _ask(client, block_hashes).status_code == 400
    client.ask.assert_not_awaited()


def test_no_store():
    assert _ask(None, ["00ff"]).status_code == 501
