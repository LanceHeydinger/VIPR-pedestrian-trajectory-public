from __future__ import annotations

import configparser
import datetime
import platform
import subprocess
from pathlib import Path
from typing import Any

def read_seqinfo(seq_dir: Path) -> dict[str, Any]:
    cfg = configparser.ConfigParser()
    cfg.read(seq_dir / "seqinfo.ini")
    section = cfg["Sequence"]
    return {
        "name": section.get("name", seq_dir.name),
        "fps": int(section.get("frameRate", "30")),
        "seq_length": int(section.get("seqLength", "0")),
        "im_width": int(section.get("imWidth", "1920")),
        "im_height": int(section.get("imHeight", "1080")),
    }

NON_CODE_DIRS = ("runs", "docs", "reports", "research_notes")

def run_metadata() -> dict[str, Any]:
    import torch

    root = Path(__file__).resolve().parent.parent

    def git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "git_commit": git("rev-parse", "--short", "HEAD") or None,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".",
                              *(f":(exclude){d}" for d in NON_CODE_DIRS))),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
