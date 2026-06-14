"""Run the full assignment artifact pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import run_evaluation
import run_training
import write_business_memo
import write_mdp_spec

from agent_biz_simulator.reporting import write_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    write_mdp_spec.main()
    if args.quick:
        _run_with_quick(run_training.main)
        _run_with_quick(run_evaluation.main)
        _run_with_quick(write_business_memo.main)
    else:
        run_training.main()
        run_evaluation.main()
        write_business_memo.main()
    write_manifest(Path.cwd())


def _run_with_quick(func: Callable[[], None]) -> None:
    import sys

    original_argv = sys.argv[:]
    try:
        sys.argv = [original_argv[0], "--quick"]
        func()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
