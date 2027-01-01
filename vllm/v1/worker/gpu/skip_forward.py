# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import chain
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import InputBatch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


class SkipForward:
    """Returns zeros in place of the model's hidden states, to fill the prefix cache
    quickly before a throughput benchmark.

    Scheduling, prefix caching, KV offloading and sampling run as usual, but the
    cached KV is garbage, so requests that hit it return wrong tokens. All KV is zeroed
    at the start, because throughput can depend on the values that requests read.
    """

    def __init__(self, model_runner: "GPUModelRunner"):
        vllm_config = model_runner.vllm_config
        parallel_config = vllm_config.parallel_config
        kv_transfer_config = vllm_config.kv_transfer_config
        kv_connector = kv_transfer_config and kv_transfer_config.kv_connector
        unsupported = {
            "speculative decoding": vllm_config.speculative_config is not None,
            "pipeline parallelism": parallel_config.pipeline_parallel_size > 1,
            # Ranks would switch at different steps and wait for each other.
            "data parallelism": parallel_config.data_parallel_size > 1,
            "EPLB": parallel_config.enable_eplb,
            "pooling models": vllm_config.model_config.runner_type == "pooling",
            # Garbage must not reach a store that other engines read.
            "auxiliary outputs": vllm_config.aux_output_config.enabled,
            f"KV connector {kv_connector}": kv_connector
            not in (None, "SimpleCPUOffloadConnector"),
        }
        if names := [name for name, used in unsupported.items() if used]:
            raise ValueError(f"Skipping the forward pass does not support {names}")

        if model_runner.execute_model_state is not None:
            raise RuntimeError("Wait for all requests to finish and try again")

        # Some models project to a smaller size than the config's hidden size.
        try:
            # Dummy runs with LoRAs unload the ones that are in use.
            hidden_states, _ = model_runner._dummy_run(
                num_tokens=1, skip_eplb=True, num_active_loras=0
            )
        except Exception:
            # The engine keeps serving: undo the dummy run's connector disable.
            model_runner.kv_connector.set_disabled(False)
            raise
        assert hidden_states is not None
        memory = model_runner.kv_caches_by_layer.memory
        with torch.inference_mode():
            for tensor in chain.from_iterable(memory.registration_tensors):
                tensor.zero_()
        self.no_hidden_states = hidden_states.new_empty(0, hidden_states.shape[-1])
        self.num_skipped = 0
        logger.warning(
            "The forward pass is skipped and the prefix cache fills with garbage. "
            "Outputs are invalid until this is disabled and the cache is reset."
        )

    def __call__(self, input_batch: InputBatch) -> torch.Tensor:
        self.num_skipped += 1
        return self.no_hidden_states.new_zeros(
            input_batch.num_tokens_after_padding, self.no_hidden_states.shape[-1]
        )
