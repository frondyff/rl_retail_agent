"""Write the MDP framing artifact."""

from __future__ import annotations

from pathlib import Path

from agent_biz_simulator.reporting import mdp_spec_markdown, write_text_artifact


def main() -> None:
    write_text_artifact(Path.cwd() / "artifacts/concepts/mdp_spec.md", mdp_spec_markdown())


if __name__ == "__main__":
    main()
