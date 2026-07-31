"""Run Computer Vision Series Phase 1."""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parent
    subprocess.run(
        [
            sys.executable,
            str(
                root
                / "experiments"
                / "computer_vision_preprocessing.py"
            ),
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
