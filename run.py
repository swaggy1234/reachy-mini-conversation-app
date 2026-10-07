"""Launch the checkout with managed dependencies and persistent local storage."""

import sys
import shutil
import sqlite3
import argparse
import subprocess
from pathlib import Path


def main() -> None:
    """Prepare the environment, optionally restore memory, and start Reachy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Wireless robot hostname or IP; omit for SDK auto-detection")
    parser.add_argument("--restore-memory", action="store_true", help="Import the included personal data on first use")
    parser.add_argument("--voice", action="store_true", help="Install optional voice identity models")
    parser.add_argument("--prepared", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not args.prepared:
        uv = shutil.which("uv")
        if uv is None:
            parser.exit(1, "Install uv first: python -m pip install uv\nThen run this command again.\n")
        result = subprocess.run(
            [
                uv,
                "run",
                "--locked",
                "--no-dev",
                "--python",
                "3.12",
                *(["--extra", "voice"] if args.voice else []),
                "python",
                str(root / "run.py"),
                "--prepared",
                *sys.argv[1:],
            ],
            cwd=root,
            check=False,
        )
        raise SystemExit(result.returncode)

    instance = root / "cache" / "reachy-instance"
    instance.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = instance / "guest_profiles.sqlite3"
    if args.restore_memory:
        if destination.exists():
            parser.exit(1, "Existing memory was left unchanged. Run without --restore-memory to use it.\n")
        source = root / "data" / "guest_profiles.sqlite3"
        if not source.is_file():
            parser.exit(1, "The included memory snapshot is missing.\n")
        with sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True) as saved:
            if saved.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                parser.exit(1, "The memory snapshot failed its integrity check.\n")
            with sqlite3.connect(destination) as restored:
                saved.backup(restored)
        destination.chmod(0o600)

    from reachy_mini import ReachyMini
    from reachy_mini_conversation_app.main import run

    settings = argparse.Namespace(
        command=None, ui=True, no_camera=False, debug=False, robot_name=None, voice_identification=args.voice
    )
    if args.host:
        robot = ReachyMini(connection_mode="network", host=args.host)
        run(settings, robot=robot, instance_path=str(instance))
    else:
        run(settings, instance_path=str(instance))


if __name__ == "__main__":
    main()
