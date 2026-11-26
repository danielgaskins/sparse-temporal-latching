"""Google Drive-first artifact persistence helper using rclone (`GDRIVE_REMOTE_DIR` or `~/.local/bin/rclone`).

Ensures bulky `.pt`, `.npz`, and `.mp4` files stream straight to Google Drive as soon as each shard/trajectory
is written and optionally evicts local shard files when `evict_local=True` to keep workspace disk tiny.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time


def resolve_rclone_bin() -> str | None:
    for candidate in (
        Path("/usr/local/bin/rclone"),
        Path.home() / ".local" / "bin" / "rclone",
    ):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("rclone")


class DriveArtifactStore:
    def __init__(self, local_root: str | Path, remote_dir: str = "ml-artifacts/sparse-temporal-latching") -> None:
        self.local_root = Path(local_root).expanduser().resolve()
        env_uri = os.environ.get("GDRIVE_REMOTE_DIR", "").strip()
        if env_uri:
            self.remote_uri = env_uri.rstrip("/")
        else:
            clean = remote_dir.strip("/")
            self.remote_uri = clean if clean.startswith("gdrive:") else f"gdrive:{clean}"
        self.rclone = resolve_rclone_bin()

    @property
    def enabled(self) -> bool:
        if not self.rclone:
            return False
        for conf in (
            Path.home() / ".config" / "rclone" / "rclone.conf",
            Path("/root/.config/rclone/rclone.conf"),
        ):
            if conf.is_file() and "[gdrive]" in conf.read_text(encoding="utf-8", errors="ignore"):
                return True
        return False

    def rel_str(self, local_path: str | Path) -> str:
        p = Path(local_path).expanduser().resolve()
        return str(p.relative_to(self.local_root)).replace("\\", "/")

    def push(self, local_path: str | Path, *, evict_local: bool = False) -> bool:
        """Upload `local_path` (file or directory) to matching relative path on Google Drive."""
        p = Path(local_path).expanduser().resolve()
        if not p.exists() or not self.enabled:
            return False
        assert self.rclone is not None
        rel = self.rel_str(p)
        dst = f"{self.remote_uri}/{rel}"
        op = ("moveto" if evict_local else "copyto") if p.is_file() else ("move" if evict_local else "copy")
        for delay in (0, 6, 15, 28, 45):
            if delay > 0:
                time.sleep(delay)
            res = subprocess.run(
                [self.rclone, op, str(p), dst, "--drive-chunk-size", "128M", "--tpslimit", "3", "--tpslimit-burst", "3", "--transfers", "2", "-q"],
                check=False,
            )
            if res.returncode == 0:
                return True
        return False

    def pull_if_missing(self, local_path: str | Path) -> bool:
        """Restore `local_path` from Google Drive if it does not already exist locally (with backoff for shared client_id quota)."""
        p = Path(local_path).expanduser().resolve()
        if p.exists():
            return True
        if not self.enabled:
            return False
        assert self.rclone is not None
        rel = self.rel_str(p)
        src = f"{self.remote_uri}/{rel}"
        p.parent.mkdir(parents=True, exist_ok=True)
        op = "copyto" if p.suffix else "copy"
        for idx, delay in enumerate((0, 6, 15, 30, 50)):
            if delay > 0:
                time.sleep(delay)
            res = subprocess.run(
                [self.rclone, op, src, str(p), "--drive-chunk-size", "128M", "--tpslimit", "3", "--tpslimit-burst", "3", "--transfers", "2", "-q"],
                check=False,
            )
            if res.returncode == 0 and p.exists():
                return True
            # If file genuinely doesn't exist on remote yet (not a rate limit), don't burn 90s retrying non-critical optional files
            if idx == 0 and p.name in ("study3_circuit_breaker.json",):
                break
        return p.exists()
