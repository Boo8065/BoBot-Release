"""Runtime paths and explicit process setup for the BoBot application."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeEnvironment:
    """Resolved paths and fixed Android target configuration."""

    project_dir: Path
    adb_path: Path
    device_id: str
    package_name: str
    activity_name: str
    screenshots_dir: Path
    logs_dir: Path


def create_runtime_environment(
    project_dir: str | Path, *, device_id: str = "emulator-5554", worker_dir=None,
) -> RuntimeEnvironment:
    """Resolve the existing BoBot paths without creating files or folders."""
    root = Path(project_dir).resolve()
    return RuntimeEnvironment(
        project_dir=root,
        adb_path=root / "dependencies" / "platform-tools" / "adb.exe",
        device_id=device_id,
        package_name="com.supercell.clashofclans",
        activity_name="com.supercell.titan.GameApp",
        screenshots_dir=(Path(worker_dir) if worker_dir else root) / "screenshots",
        logs_dir=Path(worker_dir) if worker_dir else root / "logs",
    )


def initialize_runtime_environment(
    screenshots_dir: str | Path,
    logs_dir: str | Path,
) -> None:
    """Prepare output folders and logging when the application is invoked."""
    screenshots_path = Path(screenshots_dir)
    logs_path = Path(logs_dir)
    screenshots_path.mkdir(parents=True, exist_ok=True)
    logs_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(logs_path / "bot.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
