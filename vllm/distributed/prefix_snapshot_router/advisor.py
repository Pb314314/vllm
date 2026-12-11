# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An HTTP service that serves a `SnapshotDispatcher` to routers that do not
run Python.

    python -m vllm.distributed.prefix_snapshot_router.advisor \
        --port 8300 --instance http://10.0.0.1:8000 --instance http://10.0.0.2:8000

See `docs/features/prefix_snapshot_router.md` for the endpoints.
"""

import argparse
from dataclasses import asdict
from typing import Any

import aiohttp
from aiohttp import web

from vllm.distributed.prefix_snapshot_router.dispatcher import (
    DispatchTable,
    SnapshotDispatcher,
)
from vllm.distributed.prefix_snapshot_router.mooncake import MooncakeSnapshotMatcher

DISPATCHER_KEY = web.AppKey("dispatcher", SnapshotDispatcher)
SESSION_KEY = web.AppKey("session", aiohttp.ClientSession)


async def fetch_layout(
    session: aiohttp.ClientSession, url: str
) -> dict[str, Any] | None:
    """An instance's `GET /snapshot/layout` body, None if it has no
    snapshots."""
    async with session.get(url.rstrip("/") + "/snapshot/layout") as response:
        if response.status == 404:
            return None
        response.raise_for_status()
        return await response.json()


async def _put_instance(request: web.Request) -> web.Response:
    """Add or update an instance: `{url, role?, layout?, load?}`. Without a
    `layout`, a new instance's layout is fetched from it."""
    body = await request.json()
    dispatcher = request.app[DISPATCHER_KEY]
    url = body["url"]
    layout = body.get("layout")
    if layout is None and url not in dispatcher.instances:
        layout = await fetch_layout(request.app[SESSION_KEY], url)
    try:
        instance = dispatcher.set_instance(url, role=body.get("role"), layout=layout)
    except ValueError as e:
        raise web.HTTPBadRequest(text=str(e)) from e
    if "load" in body:
        instance.load = body["load"]
    return web.json_response({"url": url, "role": instance.role})


async def _delete_instance(request: web.Request) -> web.Response:
    """Remove an instance: `{url}`."""
    body = await request.json()
    request.app[DISPATCHER_KEY].remove_instance(body["url"])
    return web.json_response({})


async def _get_instances(request: web.Request) -> web.Response:
    dispatcher = request.app[DISPATCHER_KEY]
    return web.json_response(
        [
            {
                "url": i.url,
                "role": i.role,
                "layout": None if i.layout is None else i.layout.to_json(i.epoch),
                "load": i.load,
            }
            for i in dispatcher.instances.values()
        ]
    )


async def _advise(request: web.Request) -> web.Response:
    """Score the instances for a prompt: `{token_ids, cache_salt?, lora?:
    {name, path}, instances?, record?}`. With `record`, the dispatch to the
    cheapest instance is recorded too."""
    body = await request.json()
    dispatcher = request.app[DISPATCHER_KEY]
    lora = body.get("lora")
    advice = await dispatcher.advise(
        body["token_ids"],
        cache_salt=body.get("cache_salt"),
        lora=None if lora is None else (lora["name"], lora["path"]),
        instances=body.get("instances"),
    )
    if body.get("record") and advice:
        dispatcher.record_dispatch(advice[0].instance, *advice[0].dispatch)
    return web.json_response({"instances": [asdict(a) for a in advice]})


async def _record(request: web.Request) -> web.Response:
    """Record a dispatch `{instance, dispatch: [position, snapshot_id]}` or a
    response `{instance, snapshot, dispatch?}`, with `dispatch` from the
    instance's advice."""
    body = await request.json()
    dispatcher = request.app[DISPATCHER_KEY]
    dispatch = tuple(body.get("dispatch") or (0, ""))
    if "snapshot" not in body:
        dispatcher.record_dispatch(body["instance"], *dispatch)
        return web.json_response({})
    changed = dispatcher.record_response(
        body["instance"], body["snapshot"], dispatch=dispatch
    )
    if changed:
        layout = await fetch_layout(request.app[SESSION_KEY], body["instance"])
        dispatcher.set_instance(body["instance"], layout=layout)
    return web.json_response({"epoch_changed": changed})


def build_app(dispatcher: SnapshotDispatcher) -> web.Application:
    app = web.Application()
    app[DISPATCHER_KEY] = dispatcher

    async def session_ctx(app: web.Application):
        app[SESSION_KEY] = aiohttp.ClientSession()
        yield
        await app[SESSION_KEY].close()

    app.cleanup_ctx.append(session_ctx)
    app.router.add_put("/instances", _put_instance)
    app.router.add_delete("/instances", _delete_instance)
    app.router.add_get("/instances", _get_instances)
    app.router.add_post("/advise", _advise)
    app.router.add_post("/record", _record)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to bind. The service has no authentication and fetches "
        "the URLs registered with it: expose it only to trusted routers.",
    )
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument(
        "--instance",
        action="append",
        default=[],
        help="URL[,ROLE] of an instance; ROLE is both (default), prefill or "
        "decode. Instances can also be added at runtime (PUT /instances).",
    )
    parser.add_argument("--max-snapshots", type=int, default=100_000)
    parser.add_argument("--ttl", type=float, default=600.0)
    parser.add_argument("--mooncake-url", help="Mooncake master HTTP address.")
    parser.add_argument("--mooncake-model-key")
    args = parser.parse_args()

    dispatcher = SnapshotDispatcher(
        table=DispatchTable(max_snapshots=args.max_snapshots, ttl=args.ttl),
        remote=(
            MooncakeSnapshotMatcher(args.mooncake_url, args.mooncake_model_key)
            if args.mooncake_url
            else None
        ),
    )
    app = build_app(dispatcher)

    async def register(app: web.Application) -> None:
        for spec in args.instance:
            url, _, role = spec.partition(",")
            layout = await fetch_layout(app[SESSION_KEY], url)
            dispatcher.set_instance(url, role=role or "both", layout=layout)

    app.on_startup.append(register)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
