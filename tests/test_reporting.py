from pathlib import Path

from agent_biz_simulator.reporting import (
    REQUIRED_ARTIFACTS,
    missing_required_artifacts,
    write_manifest,
)


def test_missing_required_artifacts_reports_missing_files(tmp_path: Path) -> None:
    missing = missing_required_artifacts(tmp_path)

    assert set(missing) == set(REQUIRED_ARTIFACTS)


def test_write_manifest_creates_manifest(tmp_path: Path) -> None:
    write_manifest(tmp_path)

    assert (tmp_path / "artifacts/manifest.json").exists()
