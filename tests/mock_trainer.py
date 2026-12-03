#!/usr/bin/env python
"""Mock training launcher for the in-process e2e test.

Stands in for ``il_train_launcher.py``: accepts the same CLI
surface (incl. argparse ``@argsfile`` expansion) and emits the SAME stdout
telemetry markers the real desktop trainer does (verified against desktop
backend.py:57-114), so the Runner's parsing + results path is exercised for real:

  * ``Learning iteration N/M``          → progress
  * RSL-RL metric block ``key : value`` → metric
  * ``[UnitPort][CMDMETRICS] k=v ...``  → cmdmetrics
  * ``Saving model to <path>`` + writes ``model_<N>.pt``
  * ``[UnitPort] TRAINING_LOOP_DONE``   → completion sentinel

No GPU, no Isaac — pure stdlib.
"""

import argparse
import os
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(fromfile_prefix_chars="@")
    p.add_argument("--task", default="")
    p.add_argument("--unitport_config", default="")
    p.add_argument("--log_dir", default="")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--num_envs", type=int, default=None)
    p.add_argument("--max_iterations", type=int, default=3)
    args, _unknown = p.parse_known_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    total = args.max_iterations or 3

    print(f"[UnitPort] Loading compiled config: {args.unitport_config}", flush=True)
    for i in range(1, total + 1):
        print(f"Learning iteration {i}/{total}", flush=True)
        print("#" * 40, flush=True)
        print(f"                      mean reward: {i * 0.5:.4f}", flush=True)
        print(f"              mean episode length: {i * 2}", flush=True)
        print("-" * 40, flush=True)
        print(f"[UnitPort][CMDMETRICS] stand={i * 0.2:.4f} walk={i * 0.1:.4f}", flush=True)
        ckpt = log_dir / f"model_{i}.pt"
        ckpt.write_bytes(b"MOCK_CKPT_" + str(i).encode())
        print(f"Saving model to {ckpt}", flush=True)
        time.sleep(0.02)

    print("Training time: 0.1s", flush=True)
    if os.environ.get("MOCK_TRAINER_DIE_AT_EXIT_ZERO"):
        # What Kit's shutdown does to an exception that escaped the trainer: the
        # traceback is printed and the interpreter still ends with status 0.
        print("ValueError: The observation group 'policy' contains NaN values.", flush=True)
        return 0
    print("[UnitPort] TRAINING_LOOP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
