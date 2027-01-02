# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import fields
from typing import TYPE_CHECKING, NamedTuple

import vllm.envs as envs
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.config.utils import Range
from vllm.utils.flashinfer import flashinfer_map_to_hybrid_bucket, has_flashinfer

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

_SIZE_FIELDS = frozenset({"num_tokens", "num_reqs"})


class WarmupRegime(NamedTuple):
    """Capture regime shared across batch sizes.

    Warm-up dedup assumes kernels outside `torch.compile` specialize only on
    the fields held here. `tuning_buckets` is there for FlashInfer, whose tuned
    kernels can differ per token bucket. A cuDNN winner builds its execution
    plan on first use, which FlashInfer refuses during capture. Sequence-parallel
    MoE layers see a fraction of the tokens, so that count has its own bucket.
    """

    desc_type: type[BatchExecutionDescriptor]
    attrs: tuple[tuple[str, Hashable], ...]
    one_token_per_req: bool
    compile_range: Range | None
    tuning_buckets: tuple[int, int] | None


def _warmup_regime(
    desc: BatchExecutionDescriptor,
    compilation_config: CompilationConfig,
    max_num_reqs: int,
    compile_ranges: Sequence[Range],
    sp_size: int,
) -> WarmupRegime | None:
    """Return a shared regime key, or None to warm `desc` individually."""
    if (
        desc.cg_mode == CUDAGraphMode.FULL
        and desc.uniform_token_count is None
        and desc.max_query_len is None
    ):
        # Unbounded mixed FULL graphs use num_tokens as max_query_len.
        return None
    compile_range: Range | None = None
    if compilation_config.mode == CompilationMode.VLLM_COMPILE:
        # DBO compiles each slice at its own token count.
        if desc.num_ubatches > 1:
            return None
        compile_range = compilation_config.find_compile_range(
            desc.num_tokens, compile_ranges
        )
    elif compilation_config.mode != CompilationMode.NONE:
        # Other compilers own their shape specializations.
        return None

    return WarmupRegime(
        desc_type=type(desc),
        attrs=tuple(
            (f.name, getattr(desc, f.name))
            for f in fields(desc)
            if f.name not in _SIZE_FIELDS
        ),
        one_token_per_req=desc.num_tokens == desc.dummy_num_reqs(max_num_reqs),
        compile_range=compile_range,
        tuning_buckets=(
            (
                flashinfer_map_to_hybrid_bucket(desc.num_tokens),
                flashinfer_map_to_hybrid_bucket(-(-desc.num_tokens // sp_size)),
            )
            if has_flashinfer()
            else None
        ),
    )


def descs_to_warm(
    descs: Sequence[BatchExecutionDescriptor],
    compilation_config: CompilationConfig,
    max_num_reqs: int,
    sp_size: int = 1,
) -> set[BatchExecutionDescriptor]:
    """Select the descriptors in `descs` that run an eager capture warm-up.

    Expects `descs` in capture order (widest first) so the first descriptor
    seen in each regime is the largest one. `sp_size` is the number of ranks
    that split the tokens of a sequence-parallel MoE layer.
    """
    if not envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME:
        return set(descs)
    compile_ranges = compilation_config.get_compile_ranges()
    seen: set[WarmupRegime] = set()
    to_warm: set[BatchExecutionDescriptor] = set()
    for desc in descs:
        regime = _warmup_regime(
            desc, compilation_config, max_num_reqs, compile_ranges, sp_size
        )
        if regime is None or regime not in seen:
            if regime is not None:
                seen.add(regime)
            to_warm.add(desc)
    return to_warm
