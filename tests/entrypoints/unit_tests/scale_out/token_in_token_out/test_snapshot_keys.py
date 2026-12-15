# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`GET /inference/v1/snapshot/keys`: one change log per engine, so `since`
names a version per DP rank."""

import pytest

from vllm.entrypoints.scale_out.token_in_token_out.api_router import _parse_since
from vllm.exceptions import VLLMValidationError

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
