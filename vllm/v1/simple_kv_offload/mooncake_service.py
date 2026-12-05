# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake store service: a process that owns the memory session snapshots
live in (Mooncake keeps a key's data in the process that mounted it, so it
must outlive engines). Run one per node next to a Mooncake master:

    python -m vllm.v1.simple_kv_offload.mooncake_service --segment-gb 64
"""

import argparse
import signal
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hostname", default="127.0.0.1")
    parser.add_argument("--metadata", default="http://127.0.0.1:18191/metadata")
    parser.add_argument("--master", default="127.0.0.1:50191")
    parser.add_argument("--protocol", default="tcp")
    parser.add_argument("--device", default="")
    parser.add_argument("--segment-gb", type=float, default=16)
    args = parser.parse_args()

    from mooncake.store import MooncakeDistributedStore

    store = MooncakeDistributedStore()
    rc = store.setup(
        args.hostname,
        args.metadata,
        int(args.segment_gb * (1 << 30)),
        16 << 20,
        args.protocol,
        args.device,
        args.master,
    )
    if rc != 0:
        raise SystemExit(f"Mooncake setup failed: {rc}")
    print(f"mooncake service ready: {args.segment_gb} GB", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: (store.close(), exit(0)))
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
