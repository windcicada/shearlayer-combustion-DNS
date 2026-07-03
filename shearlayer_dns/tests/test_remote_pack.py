"""Tests for building a self-contained remote smoke-run package."""

from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mom_shear_layer_validation.run_remote_pack import make_remote_pack


def test_make_remote_pack_writes_archive_commands_and_remote_runner():
    with tempfile.TemporaryDirectory() as tmp:
        result = make_remote_pack(
            output_dir=tmp,
            nx=16,
            ny=8,
            t_end=0.02,
            max_steps=20,
        )

        pack_dir = Path(result["pack_dir"])
        commands_path = Path(result["commands_path"])
        archive_path = Path(result.get("archive_path", result.get("pack_path", "")))

        assert pack_dir.exists()
        assert commands_path.exists()
        assert archive_path.exists()
        assert "python remote_run.py" in commands_path.read_text(encoding="utf-8")

        remote_run = pack_dir / "remote_run.py"
        assert remote_run.exists()
        assert pack_dir.joinpath("mom_shear_layer_validation", "run_local_debug.py").exists()

        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                names = set(zf.namelist())
            assert "remote_run.py" in names
            assert "REMOTE_RUN_COMMANDS.txt" in names
            assert "mom_shear_layer_validation/run_local_debug.py" in names


if __name__ == "__main__":
    test_make_remote_pack_writes_archive_commands_and_remote_runner()
