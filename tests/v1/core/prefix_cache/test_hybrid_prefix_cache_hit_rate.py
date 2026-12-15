# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay fixed chat histories and check per-turn cache hits and metrics."""

import asyncio
import json
from math import lcm
from uuid import uuid4

import httpx
import pytest
from openai.types.chat import ChatCompletionMessageParam
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families

from tests.utils import RemoteOpenAIServer
from vllm import envs
from vllm.entrypoints.scale_out.token_in_token_out.block_hashes import (
    prompt_block_hashes,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.multimodal.utils import encode_image_url
from vllm.utils.math_utils import round_down
from vllm.v1.engine import PrefixHashConfig

MODEL = "Qwen/Qwen3.5-0.8B"
NUM_CONVERSATIONS = 8
MAX_TOKENS = 32
# Long first turns leave room for hybrid cache alignment and MTP recomputation.
MIN_PROMPT_TOKENS = 2048
METRICS_TIMEOUT = 30


def _user_turns(conversation: int) -> list[str]:
    records = "\n".join(
        f"Sensor {conversation}-{i}: temperature {20 + i % 10} C, "
        f"humidity {40 + i % 20} percent."
        for i in range(160 + conversation)
    )
    return [
        f"Session {conversation}. Summarize these sensor readings briefly:\n{records}",
        "Which readings should an operator investigate first? Explain briefly.",
        "Suggest two checks the operator should perform next.",
    ]


async def _scheduler_block_size(client: httpx.AsyncClient) -> int:
    """Return the coarsest boundary an expected cache hit can land on.

    Mirrors `scheduler_block_size` in `resolve_kv_cache_block_sizes`, which
    the engine keeps internal: the LCM of the resolved group block sizes. A
    finer `prefix_match_unit` only adds hits, so this stays conservative.
    """
    response = await client.get("/metrics")
    response.raise_for_status()
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name != "vllm:cache_config_info":
                continue
            sizes = [
                int(value)
                for name in ("block_size", "mamba_block_size")
                if (value := sample.labels.get(name, "None")) != "None"
            ]
            assert sizes, f"no block size in {sample.labels}"
            return lcm(*sizes)
    raise AssertionError("missing vllm:cache_config_info metric")


async def _prefix_cache_counters(
    client: httpx.AsyncClient,
) -> tuple[float, float]:
    response = await client.get("/metrics")
    response.raise_for_status()
    names = ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total")
    counters: dict[str, float] = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in names:
                counters[sample.name] = counters.get(sample.name, 0) + sample.value
    assert all(name in counters for name in names), (
        f"missing prefix-cache metrics: {set(names) - counters.keys()}"
    )
    return counters[names[0]], counters[names[1]]


async def _wait_for_counters(
    client: httpx.AsyncClient, expected: tuple[float, float]
) -> None:
    """Allow engine stats to reach the frontend after completions are returned."""
    deadline = asyncio.get_running_loop().time() + METRICS_TIMEOUT
    while True:
        actual = await _prefix_cache_counters(client)
        if actual == expected:
            return
        assert all(a <= e for a, e in zip(actual, expected)), (
            f"prefix-cache counters exceeded usage: {actual=}, {expected=}"
        )
        assert asyncio.get_running_loop().time() < deadline, (
            f"prefix-cache counters did not match usage: {actual=}, {expected=}"
        )
        await asyncio.sleep(0.1)


@pytest.fixture(scope="module")
def server(request):
    mtp, prefix_caching_mode = request.param
    args = ["--enable-prompt-tokens-details"]
    env = None
    if prefix_caching_mode != "block":
        # Scale-out serves /render and the snapshot keys; dev mode the reset.
        args += ["--prefix-caching-mode", prefix_caching_mode, "--enable-scale-out"]
        env = {"VLLM_SERVER_DEV_MODE": "1"}
    if mtp:
        args += [
            "--speculative-config",
            json.dumps({"method": "mtp", "num_speculative_tokens": 1}),
        ]
    with RemoteOpenAIServer(MODEL, args, env_dict=env) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [
        pytest.param((False, "block"), id="base"),
        pytest.param((True, "block"), id="mtp"),
        pytest.param((False, "snapshot"), id="snapshot"),
        pytest.param((True, "snapshot"), id="snapshot-mtp"),
    ],
    indirect=["server"],
)
async def test_prefix_cache_hit_rate(server: RemoteOpenAIServer) -> None:
    # Isolate sessions so another conversation cannot hide a cache miss.
    salts = [uuid4().hex for _ in range(NUM_CONVERSATIONS)]
    histories: list[list[ChatCompletionMessageParam]] = [
        [] for _ in range(NUM_CONVERSATIONS)
    ]
    prompt_lengths: list[list[int]] = [[] for _ in range(NUM_CONVERSATIONS)]

    async with (
        server.get_async_client() as client,
        httpx.AsyncClient(base_url=server.url_root, timeout=METRICS_TIMEOUT) as metrics,
    ):
        block_size = await _scheduler_block_size(metrics)
        print(f"{block_size=}")

        async def run_conversation(session: int, *, replay: bool) -> tuple[int, int]:
            history = histories[session]
            queries = hits = 0
            for turn, user_text in enumerate(_user_turns(session)):
                if not replay:
                    history.append({"role": "user", "content": user_text})
                # Reuse the original replies, even if replay generates different ones.
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=history[: 2 * turn + 1],
                    temperature=0,
                    max_tokens=MAX_TOKENS,
                    extra_body={"cache_salt": salts[session]},
                )
                usage = response.usage
                assert usage is not None
                assert usage.prompt_tokens_details is not None
                prompt = usage.prompt_tokens
                cached = usage.prompt_tokens_details.cached_tokens
                context = f"{session=}, {turn=}, {replay=}: {cached=}, {prompt=}"
                assert cached is not None, context
                assert 0 <= cached < prompt, context
                assert prompt >= MIN_PROMPT_TOKENS, context
                if replay:
                    assert prompt == prompt_lengths[session][turn], context
                    # The identical request computed this whole prompt, but at
                    # least one token is always recomputed.
                    computed = prompt - 1
                elif turn:
                    computed = prompt_lengths[session][turn - 1]
                else:
                    assert cached == 0, context
                    computed = 0
                # Every token below the last reachable boundary must be reused.
                floor = max(0, round_down(computed, block_size))
                print(
                    f"{session=} {turn=} {replay=} {prompt=} {cached=} {floor=} "
                    f"hit_rate={cached / prompt:.4f}"
                )
                assert cached >= floor, (
                    f"{context}, {computed=}, {block_size=}, "
                    f"hit_rate={cached / prompt:.4f}, "
                    f"expected_hit_rate={floor / prompt:.4f}"
                )
                if not replay:
                    prompt_lengths[session].append(prompt)
                    history.append(
                        {
                            "role": "assistant",
                            "content": response.choices[0].message.content or "",
                        }
                    )
                queries += prompt
                hits += cached
            return queries, hits

        queries, hits = await _prefix_cache_counters(metrics)
        for replay in (False, True):
            counts = await asyncio.gather(
                *(run_conversation(i, replay=replay) for i in range(NUM_CONVERSATIONS))
            )
            queries += sum(prompt for prompt, _ in counts)
            hits += sum(cached for _, cached in counts)
            await _wait_for_counters(metrics, (queries, hits))


async def _cached_tokens(client: httpx.AsyncClient, prompt: list[int]) -> int:
    response = await client.post(
        "/v1/completions",
        json={"model": MODEL, "prompt": prompt, "max_tokens": 1},
    )
    response.raise_for_status()
    return response.json()["usage"]["prompt_tokens_details"]["cached_tokens"]


@pytest.mark.asyncio
@pytest.mark.skipif(
    envs.VLLM_USE_RUST_FRONTEND,
    reason="The Rust frontend does not serve the snapshot layout yet.",
)
@pytest.mark.parametrize(
    "server", [pytest.param((False, "snapshot"), id="snapshot")], indirect=True
)
async def test_snapshot_mode_resumes_from_the_deepest_state(
    server: RemoteOpenAIServer,
) -> None:
    """With `--prefix-caching-mode snapshot`, the next turn and a fork of a
    prompt both resume from the deepest state on their path, the last
    granularity boundary of the first prompt."""
    async with httpx.AsyncClient(
        base_url=server.url_root, timeout=METRICS_TIMEOUT
    ) as client:
        response = await client.get("/inference/v1/snapshot/layout")
        response.raise_for_status()
        layout = response.json()
        assert layout["resume"] == "state"
        g = layout["granularity"]
        base = uuid4().int % 10000
        prompt = [base + 1000 + i % 5000 for i in range(3 * g + g // 2)]
        assert await _cached_tokens(client, prompt) == 0
        for offset in (7000, 9000):
            turn = prompt + [base + offset + i for i in range(2 * g)]
            assert await _cached_tokens(client, turn) == 3 * g


def _image_turn(color: tuple[int, int, int], text: str) -> ChatCompletionMessageParam:
    image = Image.new("RGB", (224, 224), color=color)
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": encode_image_url(image)}},
            {"type": "text", "text": text},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.skipif(
    envs.VLLM_USE_RUST_FRONTEND,
    reason="The Rust frontend does not serve the snapshot layout yet.",
)
@pytest.mark.parametrize(
    "server", [pytest.param((False, "snapshot"), id="snapshot")], indirect=True
)
async def test_router_key_set_predicts_the_cache_hit(
    server: RemoteOpenAIServer,
) -> None:
    """A router that knows only token ids and the hash function keeps each
    engine's resumable keys from the snapshot-keys deltas. The deepest prompt
    key in that set must be the engine's cache hit, for later turns, a fork and
    images, and a prefix-cache reset must empty the set."""
    async with httpx.AsyncClient(
        base_url=server.url_root, timeout=METRICS_TIMEOUT
    ) as client:
        layout = (await client.get("/inference/v1/snapshot/layout")).json()
        config = PrefixHashConfig(
            hash_algo=layout["hash_algo"],
            hash_block_size=layout["hash_block_size"],
            none_hash=bytes.fromhex(layout["none_hash"]),
            num_lookahead_tokens=layout["lookahead"],
        )
        versions: dict[str, int] = {}
        keys: dict[str, set[str]] = {}

        async def pull() -> dict:
            since = ",".join(f"{rank}:{v}" for rank, v in versions.items())
            response = await client.get(
                "/inference/v1/snapshot/keys", params={"since": since}
            )
            response.raise_for_status()
            body = response.json()
            for rank, delta in body.items():
                rank_keys = keys.setdefault(rank, set())
                if delta["full"]:
                    rank_keys.clear()
                rank_keys.difference_update(delta["removed"])
                rank_keys.update(delta["added"])
                versions[rank] = delta["version"]
            return body

        async def predicted_and_cached(
            messages: list[ChatCompletionMessageParam],
        ) -> tuple[int, int]:
            await pull()
            rendered = await client.post(
                "/v1/chat/completions/render",
                json={"model": MODEL, "messages": messages},
            )
            rendered.raise_for_status()
            request = GenerateRequest.model_validate(rendered.json())
            block_size = config.hash_block_size
            ids = [bytes(h).hex() for h in prompt_block_hashes(request, config)]
            ids = ids[: (len(request.token_ids) - 1) // block_size]
            predicted = max(
                (
                    (i + 1) * block_size
                    for rank_keys in keys.values()
                    for i, key in enumerate(ids)
                    if key in rank_keys
                ),
                default=0,
            )
            response = await client.post(
                "/v1/chat/completions",
                json={"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS},
            )
            response.raise_for_status()
            usage = response.json()["usage"]
            return predicted, usage["prompt_tokens_details"]["cached_tokens"]

        first, second, fork = _user_turns(uuid4().int % 1000)
        turn1 = [_image_turn((255, 0, 0), first)]
        assert await predicted_and_cached(turn1) == (0, 0)
        turn2 = turn1 + [
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": second},
        ]
        predicted, cached = await predicted_and_cached(turn2)
        assert predicted == cached > 0
        forked = turn1 + [
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": fork},
        ]
        predicted, cached = await predicted_and_cached(forked)
        assert predicted == cached > 0
        # The same text with another image shares no block with the first.
        assert await predicted_and_cached([_image_turn((0, 0, 255), first)]) == (0, 0)

        (await client.post("/reset_prefix_cache")).raise_for_status()
        body = await pull()
        assert all(delta["full"] for delta in body.values())
        assert not any(keys.values())
