"""Checkout launcher safeguards for existing personal memory."""

import sys
import shutil
import subprocess
from pathlib import Path


def test_restore_never_overwrites_existing_memory(tmp_path: Path) -> None:
    """Refuse an explicit restore before importing or connecting to the robot."""
    launcher = tmp_path / "run.py"
    shutil.copyfile(Path(__file__).parents[1] / "run.py", launcher)
    database = tmp_path / "cache" / "reachy-instance" / "guest_profiles.sqlite3"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"existing personal memory")
    result = subprocess.run(
        [sys.executable, str(launcher), "--prepared", "--restore-memory"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Existing memory was left unchanged" in result.stderr
    assert database.read_bytes() == b"existing personal memory"
