# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A router's prompt block hashes of a rendered request must be byte-identical
to those of the multiprocess engine serving it, or prefix-cache matching
silently misses."""

import json
import random
from typing import Any

import pytest

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from tests.v1.core.test_prompt_block_hash_vectors import (
    _PAD_TOKEN,
    HASH_FNS,
    VECTORS,
    engine_mm_block_hashes,
)
from vllm.entrypoints.scale_out.token_in_token_out.block_hashes import (
    prompt_block_hashes,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.lora.request import LoRARequest
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.engine import PrefixHashConfig

pytestmark = pytest.mark.cpu_test

_VECTORS = json.loads(VECTORS.read_text())


def _rendered_request(
    token_ids: list[int], features: dict[str, Any] | None, cache_salt: str | None
) -> GenerateRequest:
    """The request as a router parses `/render`'s JSON response."""
    return GenerateRequest.model_validate_json(
        json.dumps(
            {
                "token_ids": token_ids,
                "features": features,
                "cache_salt": cache_salt,
                "sampling_params": {},
            }
        )
    )


def _lora_request(lora: dict[str, str] | None) -> LoRARequest | None:
    """An equal name and path as one object, as pydantic often parses them;
    with `sha256` (pickle) that hashes differently from two equal objects."""
    if lora is None:
        return None
    name = lora["name"]
    return LoRARequest(name, 1, name if lora["path"] == name else lora["path"])


def test_mm_vectors_from_json_alone():
    """The router's contract: the JSON vector inputs and the engine's hash
    parameters are all it needs to reproduce the engine's hashes."""
    for case in _VECTORS["mm_cases"]:
        hashes = prompt_block_hashes(
            # The API rejects an empty salt, which the engine hashes as no salt.
            _rendered_request(
                case["token_ids"], case["features"], case["cache_salt"] or None
            ),
            PrefixHashConfig(
                hash_algo=case["hash_algo"],
                hash_block_size=case["block_size"],
                none_hash=bytes.fromhex(_VECTORS["none_hashes"][case["hash_algo"]]),
                num_lookahead_tokens=case["num_lookahead_tokens"],
            ),
            lora_request=_lora_request(case["lora"]),
            enable_tower_connector_lora=case["enable_tower_connector_lora"],
        )
        assert [h.hex() for h in hashes] == case["block_hashes"], case["name"]


@pytest.mark.parametrize("hash_algo", ["xxhash", "xxhash_cbor"])
def test_rejects_hash_algo_with_secret_none_hash(hash_algo):
    request = _rendered_request(list(range(32)), None, None)
    config = PrefixHashConfig(hash_algo, 16, b"\0" * 8)
    with pytest.raises(ValueError, match="not collision resistant"):
        prompt_block_hashes(request, config)


def test_rejects_content_parts_the_server_expands():
    request = GenerateRequest(
        token_ids=list(range(32)),
        sampling_params={},
        content_parts=[{"type": "image_url", "image_url": {"url": "x"}}],
    )
    with pytest.raises(ValueError, match="content_parts"):
        prompt_block_hashes(request, PrefixHashConfig("sha256", 16, b"\0" * 32))


_IDENTIFIERS = ["a", "x", "img-a", "img-b", "lora", "图像-é" * 40, "f" * 64]
_SALTS = [None, "x", "a", "tenant-1", "s" * 128]


def _random_case(rng: random.Random) -> dict[str, Any]:
    """A valid rendered request: non-overlapping placeholders, some adjacent,
    and some video/audio pairs sharing one span with disjoint masks."""
    num_tokens = rng.randint(1, 80)
    items: list[tuple[str, dict[str, Any]]] = []
    offset = rng.randint(0, 8)
    while offset < num_tokens and rng.random() < 0.8:
        length = rng.randint(1, min(12, num_tokens - offset))
        if rng.random() < 0.2:
            mask = [rng.random() < 0.5 for _ in range(length)]
            shared = [("video", mask), ("audio", [not e for e in mask])]
            items += [
                (m, {"offset": offset, "length": length, "is_embed": e})
                for m, e in rng.sample(shared, 2)
            ]
        else:
            is_embed = (
                None
                if rng.random() < 0.5
                else [rng.random() < 0.7 for _ in range(length)]
            )
            items.append(
                (
                    rng.choice(["image", "audio", "video"]),
                    {"offset": offset, "length": length, "is_embed": is_embed},
                )
            )
        offset += length + rng.choice([0, 0, 1, 5])
    modalities = list(dict.fromkeys(m for m, _ in items))
    rng.shuffle(modalities)
    features: dict[str, Any] = {
        "mm_hashes": {m: [] for m in modalities},
        "mm_placeholders": {m: [] for m in modalities},
    }
    for modality, placeholder in items:
        features["mm_hashes"][modality].append(rng.choice(_IDENTIFIERS))
        features["mm_placeholders"][modality].append(placeholder)
    lora = None
    if rng.random() < 0.5:
        name = rng.choice(["x", "lora", "org/adapter", "adapter-é"])
        lora = {"name": name, "path": rng.choice([name, "/m/é", "x"])}
    return {
        "hash_algo": rng.choice(list(HASH_FNS)),
        "block_size": rng.choice([1, 2, 3, 5, 16]),
        "num_lookahead_tokens": rng.choice([0, 1, 3]),
        "lora": lora,
        "enable_tower_connector_lora": rng.random() < 0.5,
        "cache_salt": rng.choice(_SALTS),
        "token_ids": [
            rng.choice([0, 1, _PAD_TOKEN, 2**31 - 1]) for _ in range(num_tokens)
        ],
        "features": features if modalities else None,
    }


def test_matches_engine_on_random_requests(monkeypatch):
    """Ties at one offset, repeated identifiers, equal and identical LoRA and
    salt strings, the lookahead window and the unhashed tail, with this
    process's NONE_HASH set for the other algorithm."""
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    rng = random.Random(0)
    for _ in range(200):
        case = _random_case(rng)
        hash_algo = case["hash_algo"]
        init_none_hash(HASH_FNS[hash_algo])
        none_hash = kv_cache_utils.NONE_HASH
        engine_case = {
            **case,
            "features": case["features"] or {"mm_hashes": {}, "mm_placeholders": {}},
        }
        expected = engine_mm_block_hashes(engine_case)

        init_none_hash(
            HASH_FNS["sha256" if hash_algo == "sha256_cbor" else "sha256_cbor"]
        )
        hashes = prompt_block_hashes(
            _rendered_request(case["token_ids"], case["features"], case["cache_salt"]),
            PrefixHashConfig(
                hash_algo,
                case["block_size"],
                none_hash,
                case["num_lookahead_tokens"],
            ),
            lora_request=_lora_request(case["lora"]),
            enable_tower_connector_lora=case["enable_tower_connector_lora"],
        )
        assert [h.hex() for h in hashes] == expected, case
