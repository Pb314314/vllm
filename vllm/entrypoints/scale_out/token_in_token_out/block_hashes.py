# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt block hashes of a `/render` request, for routers.

They are computed by the engine's own transport and block hasher, so they are
the engine's by construction. They are for matching only: never send them to
the engine as `EngineCoreRequest.block_hashes`, which it trusts as given.
"""

import numpy as np

from vllm.entrypoints.scale_out.token_in_token_out.mm_features import (
    rebuild_mm_placeholders,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import (
    _NON_CRYPTO_HASH_FUNCTIONS,
    BlockHash,
    get_request_block_hasher,
)
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig
from vllm.v1.engine.input_processor import build_mm_features
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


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
    hash_fn = get_hash_fn_by_name(config.hash_algo)
    if hash_fn in _NON_CRYPTO_HASH_FUNCTIONS:
        raise ValueError(
            f"{config.hash_algo!r} is not collision resistant, so the engine "
            "keeps its NONE_HASH secret (see `init_none_hash`)."
        )
    if request.content_parts:
        raise ValueError(
            "content_parts are expanded by the server; hash the rendered request."
        )
    features = request.features
    engine_core_request = EngineCoreRequest(
        request_id="",
        prompt_token_ids=np.asarray(request.token_ids, dtype=np.int32),
        mm_features=(
            build_mm_features(
                features.mm_hashes,
                rebuild_mm_placeholders(features.mm_placeholders),
                {m: [None] * len(h) for m, h in features.mm_hashes.items()},
                lora_request,
                enable_tower_connector_lora,
            )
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
            hash_fn,
            config.num_lookahead_tokens,
            BlockHash(config.none_hash),
        ),
    ).block_hashes
