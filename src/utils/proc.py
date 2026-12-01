"""Readable process names on the shared server (shown by ps/top/nvidia-smi)."""
from __future__ import annotations


def set_title(name: str) -> None:
    title = f"masterC:{name}"
    try:
        import setproctitle

        setproctitle.setproctitle(title)
    except Exception:  # noqa: BLE001
        pass
    try:  # /proc/<pid>/comm (15 chars) - what nvidia-smi shows
        with open("/proc/self/comm", "w") as f:
            f.write(title[:15])
    except Exception:  # noqa: BLE001
        pass
