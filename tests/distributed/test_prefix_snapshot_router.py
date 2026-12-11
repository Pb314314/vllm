# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The router-side snapshot dispatch table, scoring and reference proxy."""

import asyncio
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.distributed.prefix_snapshot_router import (
    DispatchTable,
    ScoreConfig,
    SnapshotDispatcher,
    advisor,
    prompt_block_hashes,
    score,
)
from vllm.distributed.prefix_snapshot_router.advisor import build_app
from vllm.distributed.prefix_snapshot_router.mooncake import MooncakeSnapshotMatcher
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.prefix_snapshot import (
    SnapshotLayout,
    parse_snapshot_hint,
    snapshot_candidates,
    snapshot_id,
    snapshot_report,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

G = 16
LAYOUT = SnapshotLayout(
    namespace="vllm-test",
    granularity=G,
    hash_block_size=G,
    hash_algo="sha256_cbor",
    none_hash=b"\x01" * 32,
    lookahead=0,
    resume="kv_prefix",
)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _candidates(token_ids: Sequence[int]) -> list[tuple[int, str]]:
    return snapshot_candidates(
        prompt_block_hashes(token_ids, LAYOUT), len(token_ids), LAYOUT
    )


def _id(token_ids: Sequence[int], position: int) -> str:
    return dict(_candidates(token_ids))[position]


SYSTEM = list(range(1000, 1064))  # 4 snapshots
TURN1 = SYSTEM + list(range(2000, 2040))
TURN2 = TURN1 + list(range(3000, 3080))


def test_fork_still_hits_common_ancestor():
    table = DispatchTable()
    table.record(_id(TURN1, 96), 96, "a")
    table.add_chain(_candidates(TURN2 + [1]))
    table.record(_id(TURN2, 176), 176, "a")
    fork = TURN1 + list(range(4000, 4050))
    assert table.match(_candidates(TURN2 + [1] * 20)) == {"a": (176, _id(TURN2, 176))}
    # The deeper id of the other branch did not replace the shared one.
    assert table.match(_candidates(fork)) == {"a": (96, _id(TURN1, 96))}
    assert table.get(_id(TURN2, 176)) == (176, _id(TURN2, 160))
    assert table.get(_id(TURN2, 16)) == (16, "")


@pytest.mark.parametrize("resume, m_hbm", [("kv_prefix", 64), ("state", 0)])
def test_shared_system_prompt_found_on_every_instance(resume: str, m_hbm: int):
    """Two sessions that share only a system prompt ran on a and b: a third
    finds the system prompt on both. A KV prefix resumes at every grid
    position; a state only where the engine saved one, so for a state layout
    the router assumes none at the system prompt's end."""
    layout = replace(LAYOUT, resume=resume)
    system = list(range(7000, 7070))
    dispatcher = SnapshotDispatcher()
    for url in ("a", "b"):
        dispatcher.set_instance(url, layout=layout.to_json(epoch=1))
    prompt_a = system + list(range(8000, 8100))
    (a,) = asyncio.run(dispatcher.advise(prompt_a, instances=["a"]))
    dispatcher.record_dispatch("a", *a.dispatch)
    prompt_b = system + list(range(9000, 9100))
    (b,) = asyncio.run(dispatcher.advise(prompt_b, instances=["b"]))
    report = {"deepest": {"position": 160, "snapshot_id": _id(prompt_b, 160)}}
    dispatcher.record_response("b", {**report, "epoch": 1}, dispatch=b.dispatch)
    advice = asyncio.run(dispatcher.advise(system + list(range(10000, 10050))))
    assert {a.instance: a.m_hbm for a in advice} == {"a": m_hbm, "b": m_hbm}


def test_shared_prefix_across_sessions_and_instances():
    table = DispatchTable()
    table.record(_id(TURN1, 96), 96, "a")
    other_session = TURN1 + list(range(5000, 5100))
    table.record(_id(other_session, 192), 192, "b")
    # A third session that shares only TURN1 sees it on a, and nothing of b.
    third = TURN1 + list(range(6000, 6020))
    assert table.match(_candidates(third)) == {"a": (96, _id(TURN1, 96))}
    # Content addressing: other_session's prefix also covers TURN1 on b once
    # b reports it.
    table.record(_id(TURN1, 96), 96, "b")
    assert table.match(_candidates(third)) == {
        "a": (96, _id(TURN1, 96)),
        "b": (96, _id(TURN1, 96)),
    }


def test_redispatch_to_another_instance_adds_it_and_refreshes():
    clock = Clock()
    table = DispatchTable(ttl=10.0, clock=clock)
    snapshot = _id(TURN1, 96)
    table.record(snapshot, 96, "a")
    clock.now = 8.0
    table.record(snapshot, 96, "b")
    clock.now = 12.0
    # a's record expired, b's is fresh.
    assert table.match(_candidates(TURN2)) == {"b": (96, snapshot)}
    assert len(table) == 1


def test_epoch_drop_forgets_only_that_instance():
    table = DispatchTable()
    table.record(_id(TURN1, 96), 96, "a")
    table.record(_id(TURN1, 96), 96, "b")
    table.record(_id(TURN2, 176), 176, "a")
    table.drop_instance("a")
    assert table.match(_candidates(TURN2 + [1])) == {"b": (96, _id(TURN1, 96))}


def test_lru_bound_evicts_least_recently_recorded():
    table = DispatchTable(max_snapshots=2)
    ids = [_id(TURN2, m) for m in (16, 32, 48)]
    table.record(ids[0], 16, "a")
    table.record(ids[1], 32, "a")
    table.record(ids[0], 16, "a")  # refresh: ids[1] is now the oldest
    table.record(ids[2], 48, "a")
    assert ids[1] not in table and ids[0] in table and ids[2] in table


def test_lru_evicts_a_prefix_from_its_end():
    table = DispatchTable(max_snapshots=3)
    chain = _candidates(TURN2)[:4]
    table.add_chain(chain)
    assert [sid in table for _, sid in chain] == [True, True, True, False]
    table.record(chain[2][1], 48, "a")
    table.add_chain(_candidates(TURN1 + [5] * 50)[-1:])
    assert [sid in table for _, sid in chain] == [True, True, False, False]


def test_score():
    config = ScoreConfig(prefill_cost=1.0, remote_load_cost=0.1, queue_cost=0.5)
    assert score(1000, 0, 0, 0, config) == 1000
    assert score(1000, 800, 0, 0, config) == 200
    # Loading 600 remote tokens on top of 200 in HBM.
    assert score(1000, 200, 800, 0, config) == pytest.approx(200 + 60)
    assert score(1000, 800, 0, 100, config) == 250
    # HBM affinity beats the same prefix in the remote store.
    default = ScoreConfig()
    assert score(1000, 800, 800, 0, default) < score(1000, 0, 800, 0, default)


class FakeRemote:
    def __init__(self, hit: tuple[int, str] | None) -> None:
        self.hit = hit
        self.calls: list[tuple[int, int]] = []

    async def match(
        self,
        layout: SnapshotLayout,
        block_hashes: Sequence[BlockHash],
        num_tokens: int,
        hint_position: int,
    ) -> tuple[int, str] | None:
        self.calls.append((num_tokens, hint_position))
        return self.hit


def test_dispatcher_advice_hint_and_records():
    layout_json = LAYOUT.to_json(epoch=7)
    remote = FakeRemote((176, _id(TURN2, 176)))
    dispatcher = SnapshotDispatcher(remote=remote)
    for url in ("a", "b"):
        dispatcher.set_instance(url, layout=layout_json)
    dispatcher.set_instance("d", role="decode")
    dispatcher.record_response(
        "a",
        {"deepest": {"position": 96, "snapshot_id": _id(TURN1, 96)}, "epoch": 7},
    )
    prompt = TURN2 + [1] * 10
    a, b = asyncio.run(dispatcher.advise(prompt))
    # The remote store's hint is a's HBM hit.
    assert remote.calls == [(len(prompt), 96)]
    assert (a.instance, a.m_hbm, a.m_remote) == ("a", 96, 176)
    assert (b.instance, b.m_hbm, b.m_remote) == ("b", 0, 176)
    assert a.hint == {"position": 176, "epoch": 7}
    assert a.dispatch == (192, _id(prompt, 192))

    dispatcher.record_dispatch("a", *a.dispatch)
    assert dispatcher.table.get(a.dispatch[1]) == (192, _id(TURN2, 176))
    next_turn = prompt + [2] * 16
    assert dispatcher.table.match(_candidates(next_turn))["a"][0] == 192
    # The response reports less than estimated: the estimate and its
    # ancestors deeper than the report are dropped.
    changed = dispatcher.record_response(
        "a",
        {"deepest": {"position": 160, "snapshot_id": _id(prompt, 160)}, "epoch": 7},
        dispatch=a.dispatch,
    )
    assert not changed
    assert dispatcher.table.match(_candidates(next_turn))["a"][0] == 160

    # A new epoch drops what a held.
    changed = dispatcher.record_response(
        "a", {"deepest": {"position": 0, "snapshot_id": ""}, "epoch": 8}
    )
    assert changed and dispatcher.table.match(_candidates(next_turn)) == {}
    assert dispatcher.least_loaded("decode").url == "d"


def test_dispatcher_load_breaks_affinity():
    dispatcher = SnapshotDispatcher()
    for url in ("a", "b"):
        dispatcher.set_instance(url, layout=LAYOUT.to_json(epoch=1))
    dispatcher.record_dispatch("a", 96, _id(TURN1, 96))
    assert asyncio.run(dispatcher.advise(TURN2))[0].instance == "a"
    dispatcher.instances["a"].load = 200
    assert asyncio.run(dispatcher.advise(TURN2))[0].instance == "b"


def test_hits_count_only_ids_of_the_instance_layout():
    """An id recorded under a layout the instance no longer has (a report in
    flight across the change) is not a hit."""
    other = replace(LAYOUT, namespace="vllm-other")
    dispatcher = SnapshotDispatcher()
    dispatcher.set_instance("a", layout=LAYOUT.to_json(epoch=1))
    dispatcher.set_instance("b", layout=other.to_json(epoch=1))
    other_ids = dict(
        snapshot_candidates(prompt_block_hashes(TURN2, other), len(TURN2), other)
    )
    dispatcher.table.record(other_ids[96], 96, "a")
    advice = asyncio.run(dispatcher.advise(TURN2))
    assert {a.instance: a.m_hbm for a in advice} == {"a": 0, "b": 0}


def test_instance_without_snapshots_gets_no_hint():
    dispatcher = SnapshotDispatcher()
    dispatcher.set_instance("a")
    (a,) = asyncio.run(dispatcher.advise(TURN1))
    assert (a.hint, a.dispatch, a.m_hbm) == (None, (0, ""), 0)


def test_dispatch_position_stops_before_lookahead():
    """A prompt of at most `lookahead` tokens dispatches nothing, and the
    last block is expected only once its lookahead tokens exist."""
    layout = replace(LAYOUT, lookahead=3)
    dispatcher = SnapshotDispatcher()
    dispatcher.set_instance("a", layout=layout.to_json(epoch=1))
    for n, position in ((1, 0), (2, 0), (G + 2, 0), (G + 3, G)):
        prompt = list(range(n))
        (a,) = asyncio.run(dispatcher.advise(prompt))
        expected = snapshot_id(
            layout.namespace, prompt_block_hashes(prompt, layout), position, G
        )
        assert a.dispatch == (position, expected)


@pytest.mark.parametrize(
    "lookahead, n, position",
    [(0, 4 * G, 4 * G), (1, 4 * G + 1, 4 * G), (1, 4 * G, 0), (2, 4 * G, 3 * G)],
)
def test_state_dispatch_is_the_state_the_engine_saves(
    lookahead: int, n: int, position: int
):
    """A hybrid engine saves the prompt's state at `floor_g(n)` with lookahead
    <= 1, else at `floor_g(n - lookahead)`. With lookahead 1 and `n` on the
    grid its id needs the first generated token, so the router records
    nothing rather than a state a grid step earlier that no engine has."""
    layout = replace(LAYOUT, resume="state", lookahead=lookahead)
    dispatcher = SnapshotDispatcher()
    dispatcher.set_instance("a", layout=layout.to_json(epoch=1))
    prompt = list(range(n))
    (a,) = asyncio.run(dispatcher.advise(prompt))
    hashes = prompt_block_hashes(prompt, layout)
    assert a.dispatch == (
        position,
        snapshot_id(layout.namespace, hashes, position, G),
    )


class FakeEngine:
    """An instance that keeps every snapshot it computed and answers with the
    engine's own hint parsing and snapshot report."""

    def __init__(self, role: str = "both") -> None:
        self.role = role
        self.epoch = 1
        self.held: set[str] = set()
        self.requests: list[dict[str, Any]] = []
        self.reports: list[dict[str, Any]] = []
        # Prompt tokens at the end that the engine does not keep cached.
        self.uncached_tail = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/snapshot/layout", self._layout)
        app.router.add_post("/tokenize", self._tokenize)
        app.router.add_post("/v1/completions", self._complete)
        return app

    async def _layout(self, request: web.Request) -> web.Response:
        return web.json_response(LAYOUT.to_json(self.epoch))

    async def _tokenize(self, request: web.Request) -> web.Response:
        body = await request.json()
        return web.json_response({"tokens": [int(t) for t in body["prompt"].split()]})

    async def _complete(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        out_params = None if self.role == "decode" else self._prefill(body)
        final = {"text": "", "finish_reason": "length"}
        if not body.get("stream"):
            return web.json_response(
                {"choices": [{**final, "text": "x"}], "kv_transfer_params": out_params}
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for event in (
            {"choices": [{"text": "x", "finish_reason": None}]},
            {"choices": [final], "kv_transfer_params": out_params},
            {"choices": [], "usage": {"prompt_tokens": 1}},
        ):
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    def _prefill(self, body: dict[str, Any]) -> dict[str, Any]:
        prompt = body["prompt"]
        if isinstance(prompt, str):
            prompt = [int(t) for t in prompt.split()]
        hashes = prompt_block_hashes(prompt, LAYOUT)
        candidates = snapshot_candidates(hashes, len(prompt), LAYOUT)
        snapshot = parse_snapshot_hint(
            body.get("kv_transfer_params") or {},
            hashes,
            len(prompt),
            LAYOUT,
            self.epoch,
        )
        assert snapshot is not None
        snapshot.num_hbm_tokens = max(
            (m for m, i in candidates if i in self.held), default=0
        )
        self.held.update(i for _, i in candidates)
        report = snapshot_report(
            snapshot, hashes, len(prompt) - self.uncached_tail, LAYOUT, self.epoch
        )
        self.held.add(report["deepest"]["snapshot_id"])
        self.reports.append(report)
        out_params: dict[str, Any] = {"snapshot": report}
        if self.role == "prefill":
            out_params["remote_block_ids"] = [1, 2]
        return out_params


def _load_proxy():
    path = (
        Path(__file__).parents[2]
        / "examples/features/prefix_snapshots/snapshot_router_proxy.py"
    )
    spec = importlib.util.spec_from_file_location("snapshot_router_proxy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _with_proxy(engines: dict[str, FakeEngine], run) -> None:
    proxy = _load_proxy()
    servers = {name: TestServer(e.app()) for name, e in engines.items()}
    for server in servers.values():
        await server.start_server()
    urls = {name: str(s.make_url("")).rstrip("/") for name, s in servers.items()}
    roles = [(urls[name], engines[name].role) for name in engines]
    proxy_server = TestServer(proxy.build_app(roles))
    await proxy_server.start_server()
    try:
        async with aiohttp.ClientSession() as session:
            await run(session, str(proxy_server.make_url("/v1/completions")), urls)
    finally:
        await proxy_server.close()
        for server in servers.values():
            await server.close()


def _hints(engine: FakeEngine) -> list[Any]:
    return [r["kv_transfer_params"].get("snapshot_hint") for r in engine.requests]


def test_proxy_routes_turns_to_the_instance_holding_them():
    engines = {"a": FakeEngine(), "b": FakeEngine()}

    async def run(session: aiohttp.ClientSession, url: str, urls: dict[str, str]):
        async with session.post(url, json={"prompt": TURN1}) as r:
            assert (await r.json())["kv_transfer_params"]["snapshot"]
        # The next turn, as text and streamed, goes where the first one went.
        # Its report replaces the router's deeper estimate.
        engines["a"].uncached_tail = 32
        text = " ".join(map(str, TURN2))
        async with session.post(url, json={"prompt": text, "stream": True}) as r:
            assert b"[DONE]" in await r.read()
        # A prefix-cache reset on a: the stale hint is ignored and the
        # report's new epoch drops the router's view of a.
        engines["a"].epoch = 2
        engines["a"].held.clear()
        async with session.post(url, json={"prompt": TURN2 + [7] * 16}) as r:
            report = (await r.json())["kv_transfer_params"]["snapshot"]
        assert report["hit"]["hint_used"] == "ignored"

    asyncio.run(_with_proxy(engines, run))
    assert engines["b"].requests == []
    assert _hints(engines["a"]) == [
        {"position": 0, "epoch": 1},
        {"position": 96, "epoch": 1},
        {"position": 144, "epoch": 1},
    ]


def test_proxy_disaggregated_prefill_by_snapshot_decode_by_load():
    """The client gets the prefill's report on the final output, as from a
    colocated instance; decode gets none of the snapshot keys."""
    engines = {"p": FakeEngine("prefill"), "d": FakeEngine("decode")}
    client_params: list[Any] = []

    async def run(session: aiohttp.ClientSession, url: str, urls: dict[str, str]):
        for prompt, stream in ((TURN1, False), (TURN2, True)):
            body = {"prompt": prompt, "stream": stream}
            async with session.post(url, json=body) as r:
                assert r.status == 200
                if not stream:
                    client_params.append((await r.json())["kv_transfer_params"])
                    continue
                for line in (await r.read()).split(b"\n"):
                    if line.startswith(b"data: {"):
                        event = json.loads(line.removeprefix(b"data: "))
                        if event.get("kv_transfer_params"):
                            assert event["choices"][0]["finish_reason"]
                            client_params.append(event["kv_transfer_params"])

    asyncio.run(_with_proxy(engines, run))
    assert client_params == [{"snapshot": r} for r in engines["p"].reports]
    assert len(client_params) == 2
    assert _hints(engines["p"]) == [
        {"position": 0, "epoch": 1},
        {"position": 96, "epoch": 1},
    ]
    assert all(r["max_tokens"] == 1 for r in engines["p"].requests)
    # Decode gets the prefill's transfer params, without the snapshot keys.
    for r in engines["d"].requests:
        assert r["kv_transfer_params"] == {"remote_block_ids": [1, 2]}


def test_advisor_service():
    async def run():
        engine = FakeEngine()
        engine_server = TestServer(engine.app())
        await engine_server.start_server()
        engine_url = str(engine_server.make_url("")).rstrip("/")
        advisor = TestServer(build_app(SnapshotDispatcher()))
        await advisor.start_server()
        try:
            async with aiohttp.ClientSession() as session:

                async def call(method: str, path: str, body: Any) -> Any:
                    async with session.request(
                        method, str(advisor.make_url(path)), json=body
                    ) as r:
                        assert r.status == 200, await r.text()
                        return await r.json()

                async with session.put(
                    str(advisor.make_url("/instances")),
                    json={"url": engine_url, "role": "prefil"},
                ) as r:
                    assert r.status == 400
                await call("PUT", "/instances", {"url": engine_url})
                (advice,) = (
                    await call("POST", "/advise", {"token_ids": TURN1, "record": True})
                )["instances"]
                assert advice["hint"] == {"position": 0, "epoch": 1}
                report = {
                    "deepest": {"position": 96, "snapshot_id": _id(TURN1, 96)},
                    "epoch": 1,
                }
                await call(
                    "POST",
                    "/record",
                    {
                        "instance": engine_url,
                        "snapshot": report,
                        "dispatch": advice["dispatch"],
                    },
                )
                (advice,) = (await call("POST", "/advise", {"token_ids": TURN2}))[
                    "instances"
                ]
                assert (advice["m_hbm"], advice["hint"]["position"]) == (96, 96)
                (instance,) = await call("GET", "/instances", None)
                assert instance["layout"] == LAYOUT.to_json(1)
        finally:
            await advisor.close()
            await engine_server.close()

    asyncio.run(run())


def test_advisor_binds_localhost_by_default(monkeypatch: pytest.MonkeyPatch):
    """The advisor has no authentication and fetches URLs it is given."""
    bound: dict[str, Any] = {}
    monkeypatch.setattr(sys, "argv", ["advisor"])
    monkeypatch.setattr(advisor.web, "run_app", lambda app, **kw: bound.update(kw))
    advisor.main()
    assert bound["host"] == "127.0.0.1"


def test_mooncake_matcher_real_master():
    """Two layouts of one served model share a master; each instance sees its
    own namespace's snapshot, even when the other layout holds a deeper one.

    Against a running master: `VLLM_TEST_MC_SNAP_MASTER=host:rpc_port`,
    `VLLM_TEST_MC_SNAP_HTTP=http://host:metrics_port`, and Mooncake's Python
    package on `PYTHONPATH`."""
    master = os.environ.get("VLLM_TEST_MC_SNAP_MASTER")
    http = os.environ.get("VLLM_TEST_MC_SNAP_HTTP")
    if not master or not http:
        pytest.skip("VLLM_TEST_MC_SNAP_MASTER / VLLM_TEST_MC_SNAP_HTTP not set")
    from mooncake.store import MooncakeDistributedStore

    other = replace(LAYOUT, namespace="vllm-test-other")
    hashes = prompt_block_hashes(TURN1, LAYOUT)
    store = MooncakeDistributedStore()
    assert (
        store.setup("127.0.0.1", "P2PHANDSHAKE", 64 << 20, 16 << 20, "tcp", "", master)
        == 0
    )
    try:
        # As the Mooncake store connector registers: under the served model
        # and under the namespace itself.
        for layout in (LAYOUT, other):
            for model_key in ("router-test", layout.namespace):
                assert (
                    store.snapshot_register(
                        model_key=model_key,
                        namespace=layout.namespace,
                        granularity=layout.granularity,
                        hash_block_size=layout.hash_block_size,
                        resume=layout.resume,
                        hash_algo=layout.hash_algo,
                        none_hash=layout.none_hash,
                        key_prefixes=["rt@"],
                    )
                    == 0
                )
        commits = []
        for layout, position in ((LAYOUT, 32), (other, 64)):
            key = f"rt@{layout.namespace}"
            assert store.put(key, b"x" * 1024) == 0
            ids = [
                snapshot_id(layout.namespace, hashes, m, G)
                for m in range(G, position + 1, G)
            ]
            commits.append(
                {
                    "id": ids[-1],
                    "keys": [key],
                    "aliases": ids[:-1],
                    "position": position,
                }
            )
        assert store.snapshot_commit_batch(commits) == [0, 0]

        async def run():
            matcher = MooncakeSnapshotMatcher(http, timeout=5)
            try:
                return [
                    await matcher.match(layout, hashes, len(TURN1), hint)
                    for layout, hint in ((LAYOUT, 0), (LAYOUT, 32), (other, 0))
                ]
            finally:
                await matcher.close()

        hit, hinted, other_hit = asyncio.run(run())
        assert hit == hinted == (32, _id(TURN1, 32))
        assert other_hit == (64, snapshot_id(other.namespace, hashes, 64, G))
    finally:
        store.close()
