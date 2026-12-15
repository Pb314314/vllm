# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt block hashes of a token-in request, computed as the engine does.

A router that wants to know which prefix of a request is cached needs the
request's block hashes. This module computes them from the request that
`/render` returns (`token_ids`, `features` and `cache_salt`), so the router
never runs the tokenizer or the multimodal processor. It builds the
`EngineCoreRequest` the frontend would send, passes it through the engine's
msgpack transport, and runs the engine's own block hasher on the decoded
`Request`, so the hashes are the multiprocess engine's by construction rather
than by reimplementation.

The hashes match those of `/inference/v1/generate` for the same request, and
those of `/v1/chat/completions` when the render and API servers share the model
id and multimodal flags. They are for matching only: never send them to the
engine as `EngineCoreRequest.block_hashes`, which it trusts as given.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.config.utils import hash_factors
from vllm.entrypoints.scale_out.token_in_token_out.mm_features import (
    rebuild_mm_placeholders,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateRequest,
    MultiModalFeatures,
)
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.utils import argsort_mm_positions
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import BlockHash, get_request_block_hasher
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

# xxhash is not collision resistant, so its NONE_HASH must not leave the engine
# (#12621).
_SHAREABLE_HASH_ALGOS = ("sha256", "sha256_cbor")


def _mm_features(
    features: MultiModalFeatures,
    lora_request: LoRARequest | None,
    enable_tower_connector_lora: bool,
) -> list[MultiModalFeatureSpec]:
    """The engine's `mm_features` for `features`: sorted by offset as
    `InputProcessor` sorts them, with `InputProcessor._get_mm_identifier`'s
    identifier rule."""
    mm_placeholders = rebuild_mm_placeholders(features.mm_placeholders)
    mm_features = []
    for modality, idx in argsort_mm_positions(mm_placeholders):
        mm_hash = features.mm_hashes[modality][idx]
        identifier = mm_hash
        if enable_tower_connector_lora and lora_request is not None:
            adapter_hash = hash_factors(
                {
                    "lora_name": lora_request.lora_name,
                    "lora_path": lora_request.lora_path,
                }
            )
            identifier = f"{adapter_hash}:{mm_hash}"
        mm_features.append(
            MultiModalFeatureSpec(
                data=None,
                modality=modality,
                identifier=identifier,
                mm_position=mm_placeholders[modality][idx],
                mm_hash=mm_hash,
            )
        )
    return mm_features


def _with_first_parent(
    hash_fn: Callable[[Any], bytes], none_hash: bytes
) -> Callable[[Any], bytes]:
    """`hash_fn` with `none_hash` as the parent of the first block, which the
    block hasher always hashes first. This process's `NONE_HASH` is left
    alone, so engines with other seeds or algorithms can be hashed side by
    side, and an engine running in this process is not disturbed."""
    first = True

    def hash_with_none_hash(key: tuple[Any, ...]) -> bytes:
        nonlocal first
        if first:
            first = False
            key = (BlockHash(none_hash), *key[1:])
        return hash_fn(key)

    return hash_with_none_hash


def prompt_block_hashes(
    request: GenerateRequest,
    config: PrefixHashConfig,
    *,
    lora_request: LoRARequest | None = None,
    enable_tower_connector_lora: bool = False,
) -> list[BlockHash]:
    """Return the engine's block hashes for the full blocks of a prompt.

    Args:
        request: The request `/render` returns. The modality keys of its
            `features` must keep their order, which decides ties between
            items that share an offset, as it does in the engine.
        config: The engine's `PrefixHashConfig`.
        lora_request: The LoRA adapter the serving path resolves for the
            request, including a default multimodal LoRA on
            `/v1/chat/completions`. Only its name and path are hashed.
        enable_tower_connector_lora: The engine's
            `--enable-tower-connector-lora`.

    Returns:
        One hash per full block, as the engine's `Request.block_hashes`.

    Raises:
        ValueError: If `config.hash_algo` is an xxhash algorithm, or the
            request has `content_parts`, which the server expands itself.

    """
    if config.hash_algo not in _SHAREABLE_HASH_ALGOS:
        raise ValueError(
            f"{config.hash_algo!r} is not collision resistant, so its NONE_HASH "
            f"must not leave the engine; use one of {_SHAREABLE_HASH_ALGOS}."
        )
    if request.content_parts:
        raise ValueError(
            "content_parts are expanded by the server; hash the rendered request."
        )
    hash_fn = get_hash_fn_by_name(config.hash_algo)
    if getattr(kv_cache_utils, "NONE_HASH", None) is None:
        # The block hasher reads it; `_with_first_parent` replaces its value.
        kv_cache_utils.init_none_hash(hash_fn)

    features = request.features
    engine_core_request = EngineCoreRequest(
        request_id="",
        prompt_token_ids=np.asarray(request.token_ids, dtype=np.int32),
        mm_features=(
            _mm_features(features, lora_request, enable_tower_connector_lora)
            if features is not None
            else None
        ),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=lora_request,
        cache_salt=request.cache_salt,
        data_parallel_rank=None,
    )
    # With `sha256` (pickle), one string object referenced twice in a block
    # hashes differently from two equal ones, so the strings must be the
    # separate objects the engine decodes.
    engine_core_request = MsgpackDecoder(EngineCoreRequest).decode(
        MsgpackEncoder().encode(engine_core_request)
    )
    return Request.from_engine_core_request(
        engine_core_request,
        get_request_block_hasher(
            config.hash_block_size,
            _with_first_parent(hash_fn, config.none_hash),
            config.num_lookahead_tokens,
        ),
    ).block_hashes
