# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A minimal router that sends each request where its prompt prefix is
cached, using `vllm.distributed.prefix_snapshot_router`.

Colocated: every instance prefills and decodes.

    python snapshot_router_proxy.py --port 8000 \
        --instance http://localhost:8100 --instance http://localhost:8200

Disaggregated prefill (NIXL): requests are prefilled where their prefix is
cached and decoded on the least loaded decode instance.

    python snapshot_router_proxy.py --port 8000 \
        --prefill http://localhost:8100 --decode http://localhost:8200

Add `--mooncake-url http://<master>:<http port>` to also count what a shared
Mooncake store holds. The instances must run with prefix caching and a
cryptographic `--prefix-caching-hash-algo`. See
`docs/features/prefix_snapshot_router.md`.
"""

import argparse
import json
import uuid
from typing import Any

import aiohttp
from aiohttp import web

from vllm.distributed.prefix_snapshot_router import (
    InstanceAdvice,
    MooncakeSnapshotMatcher,
    SnapshotDispatcher,
)
from vllm.distributed.prefix_snapshot_router.advisor import fetch_layout

DISPATCHER = web.AppKey("dispatcher", SnapshotDispatcher)
SESSION = web.AppKey("session", aiohttp.ClientSession)

TOKENIZE_CHAT_FIELDS = (
    "model",
    "messages",
    "add_generation_prompt",
    "continue_final_message",
    "add_special_tokens",
    "chat_template",
    "chat_template_kwargs",
    "reasoning_effort",
    "documents",
    "tools",
)


async def tokenize(
    session: aiohttp.ClientSession, url: str, api: str, body: dict[str, Any]
) -> list[int] | None:
    """The prompt's token ids as the instances compute them, None if the
    prompt is not a single text or token prompt."""
    if api == "/v1/completions":
        prompt = body.get("prompt")
        if isinstance(prompt, list) and all(isinstance(t, int) for t in prompt):
            return prompt
        if not isinstance(prompt, str):
            return None
        request = {"prompt": prompt, "model": body.get("model")}
        if "add_special_tokens" in body:
            request["add_special_tokens"] = body["add_special_tokens"]
    else:
        for message in body.get("messages", []):
            content = message.get("content")
            if isinstance(content, list) and any(
                part.get("type") != "text" for part in content
            ):
                return None
        request = {k: body[k] for k in TOKENIZE_CHAT_FIELDS if k in body}
    async with session.post(f"{url}/tokenize", json=request) as response:
        if response.status != 200:
            return None
        return (await response.json())["tokens"]


def snapshot_report(payload: bytes) -> dict[str, Any] | None:
    """`kv_transfer_params["snapshot"]` of a response body or SSE event."""
    payload = payload.strip()
    if payload.startswith(b"data:"):
        payload = payload[len(b"data:") :].strip()
    if b'"snapshot"' not in payload:
        return None
    kv_transfer_params = json.loads(payload).get("kv_transfer_params") or {}
    return kv_transfer_params.get("snapshot")


def with_report(payload: bytes, report: dict[str, Any]) -> bytes | None:
    """A response body or SSE event with `report` added as
    `kv_transfer_params["snapshot"]`, None if it is not a final output (the
    one an engine puts its report on)."""
    prefix = b"data: " if payload.startswith(b"data:") else b""
    data = payload.removeprefix(b"data:").strip()
    if not data.startswith(b"{"):
        return None
    output = json.loads(data)
    if not any(c.get("finish_reason") for c in output.get("choices") or ()):
        return None
    params = output.get("kv_transfer_params") or {}
    output["kv_transfer_params"] = {**params, "snapshot": report}
    return prefix + json.dumps(output).encode()


async def prefill(
    session: aiohttp.ClientSession,
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
) -> dict[str, Any]:
    """Prefill on a prefill instance; returns its `kv_transfer_params`."""
    body = {
        **body,
        "stream": False,
        "max_tokens": 1,
        "kv_transfer_params": {
            **(body.get("kv_transfer_params") or {}),
            "do_remote_decode": True,
            "do_remote_prefill": False,
        },
    }
    body.pop("stream_options", None)
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = 1
    async with session.post(url, json=body, headers=headers) as response:
        response.raise_for_status()
        return (await response.json())["kv_transfer_params"]


async def handle(request: web.Request) -> web.StreamResponse:
    dispatcher, session = request.app[DISPATCHER], request.app[SESSION]
    api = request.path
    body = await request.json()
    headers = {"X-Request-Id": str(uuid.uuid4())}
    if auth := request.headers.get("Authorization"):
        headers["Authorization"] = auth

    prefill_instances = [i for i in dispatcher.instances.values() if i.role != "decode"]
    token_ids = await tokenize(session, prefill_instances[0].url, api, body)
    advice: InstanceAdvice | None = None
    if token_ids is None:
        target = min(prefill_instances, key=lambda i: i.load)
        booked = 0
    else:
        cache_salt = body.get("cache_salt")
        advice = (await dispatcher.advise(token_ids, cache_salt=cache_salt))[0]
        target = dispatcher.instances[advice.instance]
        booked = len(token_ids) - max(advice.m_hbm, advice.m_remote)
    kv_transfer_params = dict(body.get("kv_transfer_params") or {})
    if advice is not None and advice.hint is not None:
        kv_transfer_params["snapshot_hint"] = advice.hint
        dispatcher.record_dispatch(target.url, *advice.dispatch)
    if kv_transfer_params:
        body = {**body, "kv_transfer_params": kv_transfer_params}

    reports: list[dict[str, Any]] = []
    unsent: dict[str, Any] | None = None
    prefill_url = target.url
    decode = dispatcher.least_loaded("decode")
    if decode is not None:
        target.load += booked
        try:
            prefill_params = await prefill(session, target.url + api, body, headers)
        finally:
            target.load -= booked
        # Decode gets no snapshot keys; the report goes back with its output.
        if unsent := prefill_params.pop("snapshot", None):
            reports.append(unsent)
        body = {**body, "kv_transfer_params": prefill_params}
        # Decode instances are booked by requests in flight.
        target, booked = decode, 1

    target.load += booked
    try:
        async with session.post(
            target.url + api, json=body, headers=headers
        ) as upstream:
            response = web.StreamResponse(
                status=upstream.status,
                headers={
                    "Content-Type": upstream.headers.get(
                        "Content-Type", "application/json"
                    )
                },
            )
            await response.prepare(request)

            def add_report(line: bytes) -> bytes:
                # On the first final output, where a colocated instance puts it.
                nonlocal unsent
                if unsent and (added := with_report(line, unsent)) is not None:
                    unsent = None
                    return added
                return line

            rewrite = unsent is not None and upstream.status == 200
            pending = b""
            async for chunk in upstream.content.iter_any():
                *lines, pending = (pending + chunk).split(b"\n")
                if rewrite:
                    await response.write(b"".join(add_report(x) + b"\n" for x in lines))
                else:
                    await response.write(chunk)
                if decode is None and upstream.status == 200:
                    reports += filter(None, map(snapshot_report, lines))
            if rewrite:
                await response.write(add_report(pending))
            if decode is None and upstream.status == 200:
                reports += filter(None, [snapshot_report(pending)])
    finally:
        target.load -= booked
    await response.write_eof()

    for report in reports:
        changed = dispatcher.record_response(
            prefill_url,
            report,
            dispatch=advice.dispatch if advice else (0, ""),
        )
        if changed:
            layout = await fetch_layout(session, prefill_url)
            dispatcher.set_instance(prefill_url, layout=layout)
    return response


def build_app(
    instances: list[tuple[str, str]], remote: MooncakeSnapshotMatcher | None = None
) -> web.Application:
    """The proxy for `(url, role)` instances."""
    app = web.Application()
    app[DISPATCHER] = SnapshotDispatcher(remote=remote)

    async def session_ctx(app: web.Application):
        app[SESSION] = aiohttp.ClientSession()
        for url, role in instances:
            layout = await fetch_layout(app[SESSION], url)
            app[DISPATCHER].set_instance(url, role=role, layout=layout)
        yield
        await app[SESSION].close()
        if remote is not None:
            await remote.close()

    app.cleanup_ctx.append(session_ctx)
    app.router.add_post("/v1/completions", handle)
    app.router.add_post("/v1/chat/completions", handle)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--instance", action="append", default=[])
    parser.add_argument("--prefill", action="append", default=[])
    parser.add_argument("--decode", action="append", default=[])
    parser.add_argument("--mooncake-url")
    args = parser.parse_args()
    if args.instance and (args.prefill or args.decode):
        parser.error("use --instance, or --prefill with --decode")
    if bool(args.prefill) != bool(args.decode):
        parser.error("--prefill and --decode go together")
    instances = (
        [(url, "both") for url in args.instance]
        + [(url, "prefill") for url in args.prefill]
        + [(url, "decode") for url in args.decode]
    )
    remote = MooncakeSnapshotMatcher(args.mooncake_url) if args.mooncake_url else None
    web.run_app(build_app(instances, remote), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
