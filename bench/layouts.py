"""Cache layouts for CPU-01, rebuilt from the engine's own `KVCacheConfig`.

`layouts/*.json` were dumped by `dump_layout.py` from a real engine start
(dummy weights). Each group is rebuilt with the same manager class, manager
params and block size. The KV spec is a 1-head `AttentionSpec` (or the test
`MambaSpec`): the scheduler reads block sizes and manager params, not page
bytes, so tensor shapes and dtypes are not reproduced.
"""

import json
import os

from tests.v1.core.utils import (
    new_kv_cache_group,
    new_kv_cache_spec,
    new_mamba_spec,
)
from vllm.v1.core import single_type_kv_cache_manager as stm

HERE = os.path.dirname(os.path.abspath(__file__))
LAYOUT_DIR = os.path.join(HERE, "..", "layouts")


def _groups_from_dump(path: str):
    dump = json.load(open(path))

    def build():
        groups = []
        for i, g in enumerate(dump["groups"]):
            cls = getattr(stm, g["manager_cls"])
            bs = g["block_size"]
            if g["spec_cls"] == "MambaSpec":
                spec = new_mamba_spec(block_size=bs)
            else:
                spec = new_kv_cache_spec(block_size=bs, num_kv_heads=1, head_size=1)
            params = {k: v for k, v in (g["params"] or {}).items()}
            layer = cls.layer_config(spec, **params)
            names = [f"g{i}.l{j}" for j in range(g["num_layers"])]
            groups.append(new_kv_cache_group(names, layer))
        return groups

    return build, dump


def describe_groups(groups) -> str:
    return json.dumps(
        [
            (
                g.manager_config.manager_cls.__name__,
                repr(g.manager_config.params),
                g.block_size,
                len(g.layer_names),
            )
            for g in groups
        ]
    )


LAYOUTS: dict = {}
for name, fname in [
    ("fa", "qwen3_8b_cand.json"),
    ("fa_kda", "glm53flash_cand.json"),
    ("fa_swa", "gptoss20b_cand.json"),
    ("syn_mamba", "synthetic_mamba.json"),
]:
    path = os.path.join(LAYOUT_DIR, fname)
    if os.path.exists(path):
        build, dump = _groups_from_dump(path)
        LAYOUTS[name] = {
            "groups": build,
            "hash_block_size": dump["hash_block_size"],
            "source": fname,
            "cache_config": {
                k: v
                for k, v in dump["cache_config"].items()
                if k in ("block_size", "prefix_match_unit", "enable_mamba_shared_prefix_checkpoint")
                and v is not None
            },
        }
