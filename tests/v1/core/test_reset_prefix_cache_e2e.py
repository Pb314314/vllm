# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm import LLM, EngineArgs, LLMEngine, SamplingParams

PROMPTS = [
    "A robot may not injure a human being ",
    "To be or not to be,",
    "What is the meaning of life?",
    "What does the fox say? " * 20,  # Test long prompt
]


def test_reset_prefix_cache_e2e(monkeypatch):
    # "spawn" is required for test to be deterministic
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    engine_args = EngineArgs(
        model="Qwen/Qwen3-0.6B",
        gpu_memory_utilization=0.2,
        async_scheduling=True,
        max_num_batched_tokens=32,
        max_model_len=2048,
        compilation_config={"mode": 0},
        dtype="float16",
    )
    engine = LLMEngine.from_engine_args(engine_args)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=16,
    )

    # No preempt case:
    for i, prompt in enumerate(PROMPTS):
        engine.add_request("ground_truth_" + str(i), prompt, sampling_params)

    ground_truth_results = {}
    while engine.has_unfinished_requests():
        request_outputs = engine.step()
        for request_output in request_outputs:
            if request_output.finished:
                ground_truth_results[request_output.request_id] = request_output

    # Preempt case:
    for i, prompt in enumerate(PROMPTS):
        engine.add_request("preempted_" + str(i), prompt, sampling_params)

    step_id = 0
    preempted_results = {}
    while engine.has_unfinished_requests():
        if step_id == 10:
            engine.reset_prefix_cache(reset_running_requests=True)

        request_outputs = engine.step()

        for request_output in request_outputs:
            if request_output.finished:
                preempted_results[request_output.request_id] = request_output
        step_id += 1

    for i in range(len(PROMPTS)):
        ground_truth_outputs = ground_truth_results["ground_truth_" + str(i)].outputs
        preempted_outputs = preempted_results["preempted_" + str(i)].outputs
        assert isinstance(ground_truth_outputs, list)
        assert isinstance(preempted_outputs, list)
        assert ground_truth_outputs[0].text == preempted_outputs[0].text, (
            f"ground_truth_results['ground_truth_{i}'].outputs[0].text="
            f"{ground_truth_outputs[0].text} "
            f"preempted_results['preempted_{i}'].outputs[0].text="
            f"{preempted_outputs[0].text}"
        )


@pytest.mark.parametrize("enforce_eager", [True, False])
def test_skip_forward_fills_prefix_cache(enforce_eager):
    """Skipped forward passes still fill the prefix cache, and a reset brings the
    correct outputs back."""
    llm = LLM(
        model="Qwen/Qwen3-0.6B",
        gpu_memory_utilization=0.2,
        max_model_len=512,
        enforce_eager=enforce_eager,
    )
    prompts = [{"prompt_token_ids": [*range(1000 + i, 1200 + i)]} for i in range(4)]
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

    def generate():
        outputs = llm.generate(prompts, params)
        return [o.outputs[0].token_ids for o in outputs], [
            o.num_cached_tokens for o in outputs
        ]

    expected, _ = generate()
    assert llm.reset_prefix_cache()

    llm.collective_rpc("set_skip_forward", args=(True,))
    assert llm.collective_rpc("probe_forward") == [None]
    # The health probe still runs the model, so it does not count as skipped.
    assert llm.collective_rpc("set_skip_forward", args=(False,)) == [0]

    llm.collective_rpc("set_skip_forward", args=(True,))
    _, cached = generate()
    assert cached == [0] * 4
    _, cached = generate()
    assert min(cached) > 0
    assert llm.collective_rpc("set_skip_forward", args=(False,))[0] > 0

    assert llm.reset_prefix_cache()
    assert generate()[0] == expected
