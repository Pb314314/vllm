# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.worker.gpu_worker import Worker


def _worker(
    speculative_config=None,
    runner_type="generate",
    kv_connector=None,
    aux_output=False,
    **parallel,
) -> Worker:
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(runner_type=runner_type),
        aux_output_config=SimpleNamespace(enabled=aux_output),
        kv_transfer_config=kv_connector and SimpleNamespace(kv_connector=kv_connector),
        parallel_config=SimpleNamespace(
            **{
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "enable_eplb": False,
                **parallel,
            }
        ),
    )
    worker = object.__new__(Worker)
    worker.model_runner = SimpleNamespace(
        skip_forward=None,
        vllm_config=vllm_config,
        execute_model_state=None,
        _dummy_run=lambda **_: (torch.ones(1, 8, dtype=torch.float16), None),
        kv_caches_by_layer=SimpleNamespace(
            memory=SimpleNamespace(registration_tensors=((torch.ones(4),),))
        ),
    )
    return worker


@pytest.mark.parametrize(
    "unsupported,name",
    [
        ({"speculative_config": object()}, "speculative decoding"),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"data_parallel_size": 2}, "data parallelism"),
        ({"enable_eplb": True}, "EPLB"),
        ({"runner_type": "pooling"}, "pooling models"),
        ({"aux_output": True}, "auxiliary outputs"),
        ({"kv_connector": "MooncakeStoreConnector"}, "MooncakeStoreConnector"),
        ({"kv_connector": "MultiConnector"}, "MultiConnector"),
    ],
)
def test_skip_forward_rejects_unsupported_setups(unsupported, name):
    worker = _worker(**unsupported)
    with pytest.raises(ValueError, match=name):
        worker.set_skip_forward(True)
    assert worker.model_runner.skip_forward is None


def test_skip_forward_cannot_start_between_forward_and_sampling():
    """Its dummy run would discard the hidden states that are waiting to be sampled."""
    worker = _worker()
    worker.model_runner.execute_model_state = object()
    with pytest.raises(RuntimeError, match="Wait for all requests to finish"):
        worker.set_skip_forward(True)
    assert worker.model_runner.skip_forward is None


def test_skip_forward_start_keeps_loras_and_connector():
    """Its dummy run must not unload LoRAs, nor leave the connector off if it fails."""
    worker = _worker()
    runner = worker.model_runner
    runner.kv_connector = Mock()
    runner._dummy_run = Mock(side_effect=torch.OutOfMemoryError)
    with pytest.raises(torch.OutOfMemoryError):
        worker.set_skip_forward(True)
    assert runner._dummy_run.call_args.kwargs["num_active_loras"] == 0
    runner.kv_connector.set_disabled.assert_called_once_with(False)
    assert runner.skip_forward is None


def test_skip_forward_start_zeroes_kv_of_earlier_runs():
    """Nothing overwrites it, and decoding speed depended on it for a MoE model."""
    worker = _worker()
    ((kv,),) = worker.model_runner.kv_caches_by_layer.memory.registration_tensors
    worker.set_skip_forward(True)
    assert not kv.any()


def test_skip_forward_counts_passes_since_last_started():
    """A count of 0 on stop tells the caller that nothing was skipped."""
    worker = _worker(kv_connector="SimpleCPUOffloadConnector")
    assert worker.set_skip_forward(True) == 0
    hidden = worker.model_runner.skip_forward(
        SimpleNamespace(num_tokens_after_padding=4)
    )
    assert hidden.shape == (4, 8) and hidden.dtype == torch.float16
    assert worker.set_skip_forward(True) == 1  # Starting twice keeps the count.
    assert worker.set_skip_forward(False) == 1
    assert worker.model_runner.skip_forward is None
    assert worker.set_skip_forward(True) == 0
