# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from argparse import Namespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.entrypoints.scale_out.token_in_token_out.api_router import router
from vllm.entrypoints.serve.exception_handling.register import (
    init_exception_handler,
)
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.engine import PrefixHashConfig

pytestmark = pytest.mark.cpu_test


def _get(config: PrefixHashConfig | None):
    app = FastAPI()
    init_exception_handler(app)
    app.include_router(router)
    app.state.args = Namespace(log_error_stack=False)
    app.state.engine_client = MagicMock(get_prefix_hash_config=lambda: config)
    return TestClient(app).get("/inference/v1/prefix_hash_config")


@pytest.mark.parametrize(
    "hash_algo,seed,public",
    [
        ("sha256", None, True),
        ("sha256_cbor", None, True),
        ("sha256", "1234", False),
        ("xxhash", None, False),
    ],
)
def test_private_seeds_stay_private(monkeypatch, hash_algo, seed, public):
    """A `PYTHONHASHSEED` has at most 32 bits, so its hash gives it away."""
    if hash_algo == "xxhash":
        pytest.importorskip("xxhash")
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    if seed is not None:
        monkeypatch.setenv("PYTHONHASHSEED", seed)
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    kv_cache_utils.init_none_hash(get_hash_fn_by_name(hash_algo))
    none_hash = kv_cache_utils.NONE_HASH

    assert _get(PrefixHashConfig(hash_algo, 576, none_hash, 1)).json() == {
        "hash_algo": hash_algo,
        "hash_block_size": 576,
        "none_hash": none_hash.hex() if public else None,
        "num_lookahead_tokens": 1,
    }


def test_no_block_hashing():
    assert _get(None).status_code == 404
