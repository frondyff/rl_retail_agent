"""Verify the required assignment artifact contract."""

from __future__ import annotations

from pathlib import Path

from agent_biz_simulator.reporting import missing_required_artifacts


def main() -> None:
    missing = missing_required_artifacts(Path.cwd())
    if missing:
        joined = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(f"Missing required artifacts:\n{joined}")
    print("All required artifacts are present.")


if __name__ == "__main__":
    main()
