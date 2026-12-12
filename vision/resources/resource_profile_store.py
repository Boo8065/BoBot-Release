"""Persistent per-account Home Village resource snapshots."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from vision.resources.player_resource_hud import PlayerResourceHUD


RESOURCE_ORDER = ("gold", "elixir", "dark_elixir")


def _atomic_write(path: Path, content: str) -> None:
    """Write a text file safely, replacing it only after a complete write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _format_snapshot(
    hud: PlayerResourceHUD,
    captured_at: datetime,
) -> str:
    lines = [
        "BOBOT PLAYER RESOURCE SNAPSHOT",
        f"Captured: {captured_at.isoformat(timespec='seconds')}",
        f"Screenshot: {hud.screenshot_path}",
        "",
    ]

    for name in RESOURCE_ORDER:
        reading = hud.resources[name]
        amount = (
            str(reading.amount)
            if reading.amount is not None
            else "UNREADABLE"
        )
        fill = (
            f"{reading.bar.fill_ratio:.4f}"
            if reading.bar.fill_ratio is not None
            else "UNKNOWN"
        )

        lines.extend([
            f"[{name.upper()}]",
            f"Amount: {amount}",
            f"Bar fill: {fill}",
            f"Bar status: {reading.bar.status}",
            f"Bar confidence: {reading.bar.confidence:.4f}",
            f"Bar fill start X: {reading.bar.fill_start_x}",
            f"Bar region: {reading.bar.region}",
            f"Bar reason: {reading.bar.reason}",
            "",
        ])

    return "\n".join(lines)


def save_player_resource_snapshot(
    hud: PlayerResourceHUD,
    profiles_root: str | Path,
    account_id: str = "account_1",
    captured_at: datetime | None = None,
) -> Path:
    """Overwrite the account's latest resource snapshot without archiving it."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", account_id):
        raise ValueError("Invalid account_id")

    captured_at = captured_at or datetime.now()
    account_dir = Path(profiles_root) / account_id
    current_file = account_dir / "resources.txt"

    account_dir.mkdir(parents=True, exist_ok=True)

    snapshot = _format_snapshot(hud, captured_at)
    _atomic_write(current_file, snapshot)
    return current_file
