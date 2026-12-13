"""Launch stock Halo 1.3.0 pure-SFT with the non-invasive Gemma 4 E4B audio-eager hook.

Installs ``audio_eager_hook.install()`` on each torchrun rank before delegating
directly to ``scripts/training/distillation/self_distill.py`` with zero edits
to core Halo source files.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

from audio_eager_hook import install


def main() -> None:
    install()
    checkout = Path.cwd().resolve()
    entry = checkout / "scripts" / "training" / "distillation" / "self_distill.py"
    if not entry.is_file():
        raise FileNotFoundError(
            f"Run from the Halo repository root (missing {entry})."
        )
    sys.path.insert(0, str(checkout))
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
