# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pin the engine's prompt block hashes that the Rust frontend reproduces.

The Rust frontend computes prompt block hashes itself (see
`rust/src/engine-core-client/src/prompt_block_hasher.rs`), and they must be
byte-identical to the engine's. Its unit tests check them against the vectors
in `VECTORS`; this test checks that the engine still produces those same
vectors, so a change to the engine's hashing fails here instead of silently
splitting the two apart.

Each case also pins the snapshot ids a router computes from those hashes (see
`vllm/v1/core/prefix_snapshot.py`): every candidate position at twice the
block size, under the namespace `SNAPSHOT_NAMESPACE`.

If the change is intended, update the Rust hasher to match, then regenerate
the vectors by running this file directly:

    .venv/bin/python tests/v1/core/test_prompt_block_hash_vectors.py
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import regex as re
import torch

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.multimodal.utils import argsort_mm_positions
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256, sha256_cbor
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.prefix_snapshot import SnapshotLayout, snapshot_candidates
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

pytestmark = pytest.mark.cpu_test

REPO_ROOT = Path(__file__).resolve().parents[3]
VECTORS = (
    REPO_ROOT
    / "rust"
    / "src"
    / "engine-core-client"
    / "src"
    / "tests"
    / "prompt_block_hash_vectors.json"
)

HASH_FNS: dict[str, Callable[[Any], bytes]] = {
    "sha256": sha256,
    "sha256_cbor": sha256_cbor,
}

SNAPSHOT_NAMESPACE = "vllm-test"

# Token ids at every encoding-width boundary of both the pickle and CBOR
# encodings.
EDGE_TOKENS = [0, 1, 23, 24, 255, 256, 65535, 65536, 151_645, 0x7FFF_FFFF]


def _case_inputs() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    plain_prompts = [
        (16, EDGE_TOKENS * 3 + [7, 8]),
        (1, [0, 300, 70000]),
        (3, EDGE_TOKENS),
        (24, list(range(100, 150))),
        (300, [i * 7919 % 200_003 for i in range(650)]),
    ]
    extra_keys = [
        ("plain", None, None),
        ("lora", ("adapter-a", "/models/adapter-a"), None),
        ("salt", None, "tenant-1"),
        # Non-ASCII LoRA strings, and a salt long enough for pickle's 4-byte
        # string length.
        ("lora_salt", ("adapter-é", "/m/é"), "s" * 300),
    ]
    for hash_algo in HASH_FNS:
        for block_size, prompt in plain_prompts:
            cases.append(
                {
                    "name": f"plain_block_size_{block_size}",
                    "hash_algo": hash_algo,
                    "block_size": block_size,
                    "num_lookahead_tokens": 0,
                    "lora": None,
                    "cache_salt": None,
                    "prompt_token_ids": prompt,
                }
            )
        for num_lookahead_tokens in (0, 1, 3):
            for name, lora, cache_salt in extra_keys:
                cases.append(
                    {
                        "name": f"{name}_lookahead_{num_lookahead_tokens}",
                        "hash_algo": hash_algo,
                        "block_size": 5,
                        "num_lookahead_tokens": num_lookahead_tokens,
                        "lora": (
                            None if lora is None else {"name": lora[0], "path": lora[1]}
                        ),
                        "cache_salt": cache_salt,
                        "prompt_token_ids": EDGE_TOKENS * 3 + [7, 8],
                    }
                )
    return cases


def _engine_block_hashes(case: dict[str, Any]) -> list[bytes]:
    """The prompt block hashes of the engine's `Request` for this case."""
    lora = case["lora"]
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id="0",
        prompt_token_ids=case["prompt_token_ids"],
        sampling_params=sampling_params,
        pooling_params=None,
        lora_request=(
            None
            if lora is None
            else LoRARequest(
                lora_name=lora["name"], lora_int_id=1, lora_path=lora["path"]
            )
        ),
        cache_salt=case["cache_salt"],
        block_hasher=get_request_block_hasher(
            case["block_size"],
            HASH_FNS[case["hash_algo"]],
            case["num_lookahead_tokens"],
        ),
    )
    return list(request.block_hashes)


def _snapshot_ids(case: dict[str, Any], block_hashes: list[bytes]) -> list[Any]:
    """`[position, snapshot id]` of every snapshot candidate of this case."""
    layout = SnapshotLayout(
        namespace=SNAPSHOT_NAMESPACE,
        granularity=case["snapshot_granularity"],
        hash_block_size=case["block_size"],
        hash_algo=case["hash_algo"],
        none_hash=kv_cache_utils.NONE_HASH,
        lookahead=case["num_lookahead_tokens"],
        resume="kv_prefix",
    )
    return [
        list(c)
        for c in snapshot_candidates(
            block_hashes, len(case["prompt_token_ids"]), layout
        )
    ]


# One placeholder token id for every modality, so only the features tell items
# of different modalities apart.
_PAD_TOKEN = 151_655


def _mm_case(
    name: str,
    num_tokens: int,
    items: list[tuple[str, str, int, int, list[bool] | None]],
    *,
    block_size: int = 16,
    num_lookahead_tokens: int = 0,
    cache_salt: str | None = None,
    lora: tuple[str, str] | None = None,
    tower_connector_lora: bool = False,
) -> dict[str, Any]:
    """A request as `/render` returns it. `items` are (modality, mm_hash,
    offset, length, is_embed), in the key order of `features`."""
    token_ids = [i * 7919 % 150_000 for i in range(num_tokens)]
    mm_hashes: dict[str, list[str]] = {}
    mm_placeholders: dict[str, list[dict[str, Any]]] = {}
    for modality, mm_hash, offset, length, is_embed in items:
        token_ids[offset : offset + length] = [_PAD_TOKEN] * length
        mm_hashes.setdefault(modality, []).append(mm_hash)
        mm_placeholders.setdefault(modality, []).append(
            {"offset": offset, "length": length, "is_embed": is_embed}
        )
    return {
        "name": name,
        "block_size": block_size,
        "num_lookahead_tokens": num_lookahead_tokens,
        "lora": None if lora is None else {"name": lora[0], "path": lora[1]},
        "tower_connector_lora": tower_connector_lora,
        "cache_salt": cache_salt,
        "token_ids": token_ids,
        "features": {"mm_hashes": mm_hashes, "mm_placeholders": mm_placeholders},
    }


def _mm_case_inputs() -> list[dict[str, Any]]:
    a, b, c = "img-a", "img-b", "img-c"
    av_mask = [i % 2 == 0 for i in range(8)]
    av_mask_inv = [not e for e in av_mask]
    timestamps = [False] + [True] * 6 + [False]
    adapter = ("org/adapter", "org/adapter")
    cases = [
        _mm_case("image_in_block", 48, [("image", a, 18, 8, None)]),
        _mm_case("image_spans_boundary", 48, [("image", a, 10, 12, None)]),
        _mm_case("image_block_aligned", 48, [("image", a, 16, 16, None)]),
        _mm_case(
            "image_ends_on_boundary_next_starts_there",
            48,
            [("image", a, 8, 8, None), ("image", b, 16, 8, None)],
        ),
        _mm_case(
            "two_images_one_block",
            32,
            [("image", a, 2, 4, None), ("image", b, 8, 5, None)],
        ),
        _mm_case(
            "same_identifier_twice_one_block",
            32,
            [("image", a, 2, 4, None), ("image", a, 8, 5, None)],
        ),
        _mm_case(
            "image_at_offset_0_with_salt",
            40,
            [("image", a, 0, 10, None)],
            cache_salt="tenant-1",
        ),
        _mm_case("image_partly_in_tail", 40, [("image", a, 28, 10, None)]),
        _mm_case("image_wholly_in_tail", 40, [("image", a, 33, 6, None)]),
        _mm_case("image_covers_4_blocks", 80, [("image", a, 5, 50, None)]),
        _mm_case(
            "image_only_in_lookahead_1",
            33,
            [("image", a, 32, 1, None)],
            num_lookahead_tokens=1,
        ),
        _mm_case(
            "image_only_in_lookahead_3",
            35,
            [("image", a, 32, 3, None)],
            num_lookahead_tokens=3,
        ),
        _mm_case("video_is_embed_mask", 40, [("video", a, 12, 8, timestamps)]),
        _mm_case("video_is_embed_none", 40, [("video", a, 12, 8, None)]),
        _mm_case("audio_identifier_a", 40, [("audio", a, 12, 8, None)]),
        _mm_case("image_identifier_a", 40, [("image", a, 12, 8, None)]),
        _mm_case(
            "key_order_video_audio_image_offsets_reversed",
            64,
            [
                ("video", c, 40, 12, None),
                ("audio", b, 20, 10, None),
                ("image", a, 4, 8, None),
            ],
        ),
        _mm_case(
            "shared_span_video_first",
            32,
            [("video", b, 4, 8, av_mask), ("audio", c, 4, 8, av_mask_inv)],
        ),
        _mm_case(
            "shared_span_audio_first",
            32,
            [("audio", c, 4, 8, av_mask_inv), ("video", b, 4, 8, av_mask)],
        ),
        _mm_case("image_salt_empty", 40, [("image", a, 12, 8, None)], cache_salt=""),
        _mm_case(
            "lora_name_equals_path",
            40,
            [("image", a, 2, 6, None), ("image", a, 20, 6, None)],
            lora=adapter,
            cache_salt="tenant-1",
        ),
        _mm_case(
            "lora_tower_connector",
            40,
            [("image", a, 2, 6, None), ("image", a, 20, 6, None)],
            lora=adapter,
            tower_connector_lora=True,
        ),
        _mm_case(
            "non_ascii_identifier_over_255_bytes",
            40,
            [("image", "图像-é" * 40, 12, 8, None)],
        ),
    ]
    multi_image = [
        ("image", a, 1, 3, None),
        ("image", b, 6, 7, None),
        ("image", c, 14, 2, None),
    ]
    for block_size in (1, 5, 16):
        cases.append(
            _mm_case(
                f"three_images_block_size_{block_size}",
                24,
                multi_image,
                block_size=block_size,
            )
        )
    for num_lookahead_tokens in (0, 1, 3):
        cases.append(
            _mm_case(
                f"lora_tower_salt_spanning_lookahead_{num_lookahead_tokens}",
                50,
                [("image", a, 10, 12, None), ("audio", b, 30, 5, None)],
                block_size=5,
                num_lookahead_tokens=num_lookahead_tokens,
                cache_salt="tenant-1",
                lora=("adapter-é", "/m/é"),
                tower_connector_lora=True,
            )
        )
    return [
        {"hash_algo": hash_algo, **case} for hash_algo in HASH_FNS for case in cases
    ]


def engine_mm_block_hashes(case: dict[str, Any]) -> list[str]:
    """The prompt block hashes of the multiprocess engine's `Request` for a
    `mm_cases` case: `mm_features` as `InputProcessor` builds them from the
    processor's outputs, sent through the engine's msgpack transport."""
    lora = case["lora"]
    lora_request = (
        None
        if lora is None
        else LoRARequest(lora_name=lora["name"], lora_int_id=1, lora_path=lora["path"])
    )
    features = case["features"]
    mm_hashes = features["mm_hashes"]
    mm_positions = {
        modality: [
            PlaceholderRange(
                offset=p["offset"],
                length=p["length"],
                is_embed=(
                    None
                    if p["is_embed"] is None
                    else torch.tensor(p["is_embed"], dtype=torch.bool)
                ),
            )
            for p in ranges
        ]
        for modality, ranges in features["mm_placeholders"].items()
    }
    input_processor = InputProcessor.__new__(InputProcessor)
    input_processor.lora_config = SimpleNamespace(
        enable_tower_connector_lora=case["tower_connector_lora"]
    )
    mm_features = [
        MultiModalFeatureSpec(
            data=None,
            modality=modality,
            identifier=input_processor._get_mm_identifier(
                mm_hashes[modality][idx], lora_request
            ),
            mm_position=mm_positions[modality][idx],
            mm_hash=mm_hashes[modality][idx],
        )
        for modality, idx in argsort_mm_positions(mm_positions)
    ]
    request = EngineCoreRequest(
        request_id="0",
        prompt_token_ids=case["token_ids"],
        mm_features=mm_features,
        sampling_params=SamplingParams(max_tokens=17),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=lora_request,
        cache_salt=case["cache_salt"],
        data_parallel_rank=None,
    )
    request = MsgpackDecoder(EngineCoreRequest).decode(
        MsgpackEncoder().encode(_with_packed_prompt(request))
    )
    block_hasher = get_request_block_hasher(
        case["block_size"],
        HASH_FNS[case["hash_algo"]],
        case["num_lookahead_tokens"],
    )
    request = Request.from_engine_core_request(request, block_hasher)
    return [block_hash.hex() for block_hash in request.block_hashes]


def _engine_vectors() -> dict[str, Any]:
    """Compute every vector with the engine's default NONE_HASH seed, which is
    what an engine without PYTHONHASHSEED sends the frontend."""
    saved_seed = os.environ.pop("PYTHONHASHSEED", None)
    try:
        none_hashes: dict[str, str] = {}
        cases = []
        mm_cases = []
        for hash_algo, hash_fn in HASH_FNS.items():
            init_none_hash(hash_fn)
            none_hashes[hash_algo] = kv_cache_utils.NONE_HASH.hex()
            for case in _case_inputs():
                if case["hash_algo"] == hash_algo:
                    block_hashes = _engine_block_hashes(case)
                    case["block_hashes"] = [h.hex() for h in block_hashes]
                    case["snapshot_granularity"] = 2 * case["block_size"]
                    case["snapshot_ids"] = _snapshot_ids(case, block_hashes)
                    cases.append(case)
            for case in _mm_case_inputs():
                if case["hash_algo"] == hash_algo:
                    case["block_hashes"] = engine_mm_block_hashes(case)
                    mm_cases.append(case)
    finally:
        if saved_seed is not None:
            os.environ["PYTHONHASHSEED"] = saved_seed
    return {
        "none_hashes": none_hashes,
        "snapshot_namespace": SNAPSHOT_NAMESPACE,
        "cases": cases,
        "mm_cases": mm_cases,
    }


def _format(vectors: dict[str, Any]) -> str:
    text = json.dumps(vectors, indent=2, ensure_ascii=False)
    # Keep each token id and is_embed list on one line.
    text = re.sub(
        r"\[[\d,\s]+\]|\[\s*(?:true|false)(?:,\s*(?:true|false))*\s*\]",
        lambda m: json.dumps(json.loads(m[0])),
        text,
    )
    return text + "\n"


def test_engine_matches_frontend_prompt_block_hash_vectors():
    assert VECTORS.is_file(), f"missing {VECTORS}"
    vectors = json.loads(VECTORS.read_text())
    engine_vectors = _engine_vectors()
    assert vectors.pop("mm_cases") == engine_vectors.pop("mm_cases"), (
        "The engine's multimodal prompt block hashes no longer match the "
        "`mm_cases` vectors that routers are tested against. If intended, "
        "regenerate the vectors with "
        "`.venv/bin/python tests/v1/core/test_prompt_block_hash_vectors.py`."
    )
    assert vectors == engine_vectors, (
        "The engine's prompt block hashes no longer match the vectors that the "
        "Rust frontend's hasher is tested against. Update "
        "rust/src/engine-core-client/src/prompt_block_hasher.rs to match, then "
        "regenerate the vectors with "
        "`.venv/bin/python tests/v1/core/test_prompt_block_hash_vectors.py`."
    )


if __name__ == "__main__":
    VECTORS.write_text(_format(_engine_vectors()))
    print(f"wrote {VECTORS}")
