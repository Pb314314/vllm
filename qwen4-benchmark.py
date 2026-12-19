"""Run in each checkout with the same local weights and a different output file.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=2 python qwen4-benchmark.py MODEL ARM OUTPUT.jsonl

Use one GB200 per run. Run main first on one node and snapshot first on the other.
Repeat zero fills the cache. Time repeats 1-3, including scheduler and GPU work.
"""

import json
import random
import sys
import time

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

model, arm, path = sys.argv[1:]
llm = LLM(
    model=model,
    language_model_only=True,
    skip_tokenizer_init=True,
    enable_prefix_caching=True,
    max_model_len=8192,
    max_num_batched_tokens=8192,
    max_num_seqs=128,
    enforce_eager=True,
    kv_cache_memory_bytes=12 * 1024**3,
    seed=17,
)
manager = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager
print(
    "COORDINATOR",
    type(manager.coordinator).__name__,
    manager.block_pool.num_gpu_blocks,
    flush=True,
)
params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True, detokenize=False)


def toks(seed, n):
    return random.Random(seed).choices(range(1000, 14000), k=n)


def run(prompts):
    t = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    dt = time.perf_counter() - t
    assert len(outputs) == len(prompts)
    hits = [o.num_cached_tokens for o in outputs]
    output = [len(o.outputs[0].token_ids) for o in outputs]
    assert set(output) == {32}
    return {
        "seconds": dt,
        "hit_tokens": sum(hits),
        "prompt_tokens": sum(len(p["prompt_token_ids"]) for p in prompts),
        "output_tokens": sum(output),
        "output_tps": sum(output) / dt,
    }


run([TokensPrompt(prompt_token_ids=toks(100 + i, 4224)) for i in range(8)])
for c in [1, 4, 8, 16, 32, 64, 96, 128]:
    assert manager.reset_prefix_cache()
    prefixes = [toks(900000 * c + i, 4096) for i in range(c)]
    for rep in range(4):
        prompts = [
            TokensPrompt(prompt_token_ids=k + toks(9000 + rep * 1000 + i, 128))
            for i, k in enumerate(prefixes)
        ]
        row = dict(arm=arm, concurrency=c, repeat=rep, **run(prompts))
        with open(path, "a") as f:
            print(json.dumps(row), file=f)
        print(
            "SAMPLE",
            c,
            rep,
            round(row["output_tps"], 1),
            round(row["hit_tokens"] / row["prompt_tokens"], 3),
            flush=True,
        )
