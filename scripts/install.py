"""Install the same engine and models for a source checkout or a bundled runtime."""
import argparse
from pathlib import Path
import subprocess
import sys

from download import main as download_models

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    flavor = "cpu" if args.cpu_only else "cu128"

    def pip(*arguments: str) -> None:
        subprocess.run(
            [sys.executable, "-m", "pip", "--disable-pip-version-check", "install", *arguments],
            cwd=ROOT, check=True,
        )

    pip("-r", str(ROOT / "requirements.txt"))
    pip(
        f"torch==2.8.0+{flavor}", f"torchaudio==2.8.0+{flavor}",
        "--index-url", f"https://download.pytorch.org/whl/{flavor}",
        "--extra-index-url", "https://pypi.org/simple",
    )
    download_models()
    subprocess.run([sys.executable, "-X", "utf8", "-m", "app", "--check-install"],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
