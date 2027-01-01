# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Failure reporting and cache fill in the Python serving benchmark."""

import asyncio
import json
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.lib.skip_forward import SkipForward
from vllm.benchmarks.serve import add_cli_args, main_async
from vllm.utils.argparse_utils import FlexibleArgumentParser


async def _run_benchmark(
    app: web.Application,
    tmp_path: Path,
    prompts: list[str],
    *extra_args: str,
    num_prompts: int | None = None,
):
    dataset = tmp_path / "requests.jsonl"
    dataset.write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts))
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    async with TestServer(app) as server:
        args = parser.parse_args(
            [
                f"--base-url={str(server.make_url('')).rstrip('/')}",
                "--model=stub",
                "--dataset-name=custom",
                f"--dataset-path={dataset}",
                "--skip-tokenizer-init",
                f"--num-prompts={num_prompts or len(prompts)}",
                "--ready-check-timeout-sec=0",
                *extra_args,
            ]
        )
        return await main_async(args)


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,endpoint",
    [("openai", "/v1/completions"), ("openai-embeddings", "/v1/embeddings")],
)
async def test_measured_failures_by_status(
    backend: str, endpoint: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    prompts = ["ok", "503", "429", "429", "invalid"]

    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        if "cache_salt" in body:
            return web.Response(status=502)  # Warmup, not a measured failure.
        prompt = body.get("prompt", body.get("input"))
        if prompt == "invalid":
            return web.Response(text="not JSON\n\n")
        if prompt != "ok":
            return web.Response(status=int(prompt))
        if backend == "openai":
            return web.Response(
                text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
            )
        return web.json_response({"usage": {"prompt_tokens": 1}})

    app = web.Application()
    app.router.add_post(endpoint, handle)
    await _run_benchmark(
        app,
        tmp_path,
        prompts,
        f"--backend={backend}",
        f"--endpoint={endpoint}",
        "--num-warmups=1",
        "--save-result",
        f"--result-dir={tmp_path}",
        "--result-filename=result.json",
    )

    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["completed"] == 1
    assert saved["failed_by_status"] == {"429": 2, "503": 1, "unknown": 1}
    assert "errors" not in saved
    assert "429=2, 503=1, unknown=1" in capsys.readouterr().out


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_status,expected",
    [(200, ["start", "stop"]), (409, ["start"]), (502, ["start", "stop"])],
)
async def test_profile_cleanup_after_start(start_status, expected, tmp_path: Path):
    calls = []

    async def profile(request: web.Request) -> web.Response:
        cmd = request.match_info["cmd"]
        calls.append(cmd)
        return web.Response(status=start_status if cmd == "start" else 200)

    async def completions(request: web.Request) -> web.Response:
        return web.Response(
            text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
        )

    app = web.Application()
    app.router.add_post("/{cmd}_profile", profile)
    app.router.add_post("/v1/completions", completions)
    result = await _run_benchmark(app, tmp_path, ["hello"], "--profile")

    assert result["completed"] == 1
    assert calls == expected


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_cache_fill_finishes_before_measured_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fill requests must match measured ones in everything the prefix cache keys
    on (no salt, same LoRA assignment), finish first, and stay out of the results."""
    prompts = ["a", "b", "c", "d", "e"]
    samples = [
        SampleRequest(prompt=p, prompt_len=1, expected_output_len=7) for p in prompts
    ]
    monkeypatch.setattr(
        "vllm.benchmarks.serve.get_samples",
        lambda args, _: samples[: args.num_prompts],
    )
    events = []

    async def completions(request: web.Request) -> web.Response:
        body = await request.json()
        assert "cache_salt" not in body
        events.append(("start", body["prompt"], body["model"], body["max_tokens"]))
        await asyncio.sleep(0.2 if body["prompt"] in "ab" else 0.01)
        events.append(("end", body["prompt"]))
        return web.Response(
            text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
        )

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    result = await _run_benchmark(
        app,
        tmp_path,
        prompts,
        "--num-cache-fill-prompts=2",
        "--lora-modules",
        "x",
        "y",
        "--lora-assignment=round-robin",
        num_prompts=3,
    )

    assert sorted(e for e in events[:4] if e[0] == "start") == [
        ("start", "a", "x", 7),
        ("start", "b", "y", 7),
    ]
    assert sorted(e for e in events[4:] if e[0] == "start") == [
        ("start", "c", "x", 7),
        ("start", "d", "y", 7),
        ("start", "e", "x", 7),
    ]
    assert result["completed"] == 3
    assert result["num_prompts"] == 3
    assert result["num_cache_fill_prompts"] == 2
    # A server that is slow only while the cache is cold must not go unnoticed.
    assert result["cache_fill_duration"] >= 0.2
    assert result["cache_fill_mean_ttft_ms"] >= 200 > result["mean_ttft_ms"]


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_failed_cache_fill_stops_the_run(tmp_path: Path):
    prompts = []

    async def completions(request: web.Request) -> web.Response:
        prompts.append((await request.json())["prompt"])
        return web.Response(status=503)

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    with pytest.raises(ValueError, match="2 of 2 cache fill requests failed"):
        await _run_benchmark(
            app,
            tmp_path,
            ["a", "b", "c"],
            "--num-cache-fill-prompts=2",
            "--disable-shuffle",
            num_prompts=1,
        )
    assert sorted(prompts) == ["a", "b"]


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "num_prompts,error",
    [(2, "need 4 prompts, but the dataset gave 3"), (-1, "positive")],
)
async def test_cache_fill_needs_enough_distinct_prompts(
    num_prompts, error, tmp_path: Path
):
    """Oversampling or a short draw would silently measure filled or fewer prompts."""
    with pytest.raises(ValueError, match=error):
        await _run_benchmark(
            web.Application(),
            tmp_path,
            ["a", "b", "c"],
            "--num-cache-fill-prompts=2",
            num_prompts=num_prompts,
        )


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_cache_fill_rejects_requests_with_several_prompts(tmp_path: Path):
    """The fill is counted in prompts, but the requests are split after batching."""
    with pytest.raises(ValueError, match="does not support .*--random-batch-size"):
        await _run_benchmark(
            web.Application(),
            tmp_path,
            ["a", "b"],
            "--num-cache-fill-prompts=1",
            "--random-batch-size=2",
        )


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_status,fill_status,skipped,error",
    [
        (200, 200, ["3", "3"], None),
        (200, 200, ["3", "0"], "did not skip the forward pass on every worker"),
        (200, 503, ["3", "3"], "cache fill requests failed"),
        (200, 200, None, "disconnected"),
        (500, 200, ["0", "0"], r"set_skip_forward\(True\) failed with HTTP 500"),
    ],
)
async def test_forward_pass_is_skipped_only_during_cache_fill(
    start_status, fill_status, skipped, error, tmp_path: Path
):
    """A measured request must never run with the forward pass skipped, and the
    server must not be left in that state or with garbage KV."""
    events = []
    cleared = [False, "reset"] * 3

    async def collective_rpc(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["method"] == "set_skip_forward"
        events.append(body["args"][0])
        if body["args"][0]:
            return web.json_response({"results": ["0", "0"]}, status=start_status)
        if skipped is None and events.count(False) == 1:
            request.transport.close()  # Lose the first switch-off.
        return web.json_response({"results": skipped or ["3", "3"]})

    async def reset_prefix_cache(request: web.Request) -> web.Response:
        assert request.query["reset_external"] == "true"
        events.append("reset")
        if events.count("reset") == 1:
            request.transport.close()
        return web.json_response({"success": events.count("reset") == 3})

    async def completions(request: web.Request) -> web.Response:
        filling = events[-1] is True or events[-1] == "fill"
        events.append("fill" if filling else "measure")
        await asyncio.sleep(0.02)
        return web.Response(
            text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n',
            status=fill_status if filling else 200,
        )

    app = web.Application()
    app.router.add_post("/collective_rpc", collective_rpc)
    app.router.add_post("/reset_prefix_cache", reset_prefix_cache)
    app.router.add_post("/v1/completions", completions)
    run = _run_benchmark(
        app,
        tmp_path,
        ["a", "b", "c"],
        "--num-cache-fill-prompts=2",
        "--skip-forward-during-cache-fill",
        "--ignore-eos",
        num_prompts=1,
    )
    if error is None:
        result = await run
        assert events == [True, "fill", "fill", False, "measure", *cleared]
        assert result["completed"] == 1
        assert result["generated_texts_invalid"] is True
        assert "cache_fill_duration" not in result  # It ran no model.
    else:
        with pytest.raises(
            (RuntimeError, ValueError, aiohttp.ClientError), match=error
        ):
            await run
        assert events[-6:] == cleared


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize("dev_mode", [True, False])
async def test_failed_skip_forward_cleanup_is_reported(
    dev_mode, tmp_path: Path, monkeypatch, capsys
):
    """Cleanup that gets HTTP 404 is reported, unless nothing was ever skipped."""
    monkeypatch.setattr("vllm.benchmarks.lib.skip_forward.CLEAR_ATTEMPTS", 1)

    async def collective_rpc(request: web.Request) -> web.Response:
        enabled = (await request.json())["args"][0]
        status = 200 if dev_mode and enabled else 404
        return web.json_response({"results": ["0"]}, status=status)

    app = web.Application()
    app.router.add_post("/collective_rpc", collective_rpc)
    app.router.add_post(
        "/v1/completions",
        lambda _: web.Response(
            text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
        ),
    )
    with pytest.raises(RuntimeError, match="failed with HTTP 404"):
        await _run_benchmark(
            app,
            tmp_path,
            ["a", "b"],
            "--num-cache-fill-prompts=1",
            "--skip-forward-during-cache-fill",
            "--ignore-eos",
            num_prompts=1,
        )
    warned = "could not clear the garbage KV" in capsys.readouterr().out
    assert warned == dev_mode


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize("args", [["--ignore-eos"], ["--num-cache-fill-prompts=1"]])
async def test_skip_forward_requires_cache_fill_and_fixed_lengths(args, tmp_path: Path):
    with pytest.raises(ValueError, match="requires --num-cache-fill-prompts and"):
        await _run_benchmark(
            web.Application(),
            tmp_path,
            ["a", "b"],
            "--skip-forward-during-cache-fill",
            *args,
        )


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_interrupted_skip_forward_cleanup_is_reported(unused_tcp_port, capsys):
    """Interrupting the retries must still tell the user to restart the server."""

    async def run():
        async with SkipForward(f"http://127.0.0.1:{unused_tcp_port}", None, None) as s:
            s.needs_clear = True

    task = asyncio.create_task(run())
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "could not clear the garbage KV" in capsys.readouterr().out
