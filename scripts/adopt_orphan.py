#!/usr/bin/env python3
"""Adopt untracked Colab GPU runtime assignments into local colab-cli session state."""

from __future__ import annotations

import argparse
from datetime import datetime
from colab_cli.common import state
from colab_cli.state import SessionState


def main() -> None:
    parser = argparse.ArgumentParser(description="Adopt untracked Colab GPU assignments.")
    parser.add_argument("--gpus", default="G4,A100,H100,L4", help="Comma-separated GPU types to adopt")
    parser.add_argument("--prefix", default="llm", help="Session name prefix")
    args = parser.parse_args()

    allowed = {g.strip().upper() for g in args.gpus.split(",") if g.strip()}
    local_sessions, assignments = state.sync_sessions()
    known_endpoints = {s.endpoint: s.name for s in local_sessions.values()}

    adopted = 0
    for a in assignments:
        accel = a.accelerator.value.upper()
        if accel not in allowed:
            continue
        if a.endpoint in known_endpoints:
            print(f"ALREADY_TRACKED={known_endpoints[a.endpoint]} ENDPOINT={a.endpoint}")
            continue
        name = f"{args.prefix}-{accel.lower()}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        info = a.runtime_proxy_info
        s = SessionState(
            name=name,
            token=info.token,
            url=info.url,
            endpoint=a.endpoint,
            token_expires_at=info.expires_at(),
            variant=a.variant.name,
            accelerator=accel,
            machine_shape=a.machine_shape.name,
        )
        state.store.add(s)
        adopted += 1
        print(f"ADOPTED_SESSION={name} ENDPOINT={a.endpoint}")

    if adopted == 0 and not known_endpoints:
        print("NO_SESSION_TO_ADOPT")


if __name__ == "__main__":
    main()
