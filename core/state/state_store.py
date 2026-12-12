"""Atomic JSON persistence for BoBot application and account state."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

from core.state.state_models import (
    new_application_state,
    new_account_state,
    validate_application_state,
    validate_account_state,
)


class StateStoreError(RuntimeError):
    """Raised when persisted state cannot be safely loaded or validated."""


class StateStore:
    """Load and save versioned application and account state."""

    def __init__(self, profiles_root: str | Path) -> None:
        self.profiles_root = Path(profiles_root)

    @property
    def application_state_path(self) -> Path:
        return self.profiles_root / "application_state.json"

    def account_state_path(self, account_id: str) -> Path:
        # Validate the identifier before using it in a filesystem path.
        new_account_state(account_id)
        return self.profiles_root / account_id / "account_state.json"

    @staticmethod
    def _atomic_write_json(path: Path, state: dict[str, Any]) -> None:
        """Write JSON to a temporary file and atomically replace the target."""
        content = json.dumps(
            state,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n"

        path.parent.mkdir(parents=True, exist_ok=True)

        file_descriptor = None
        temporary_path: Path | None = None

        try:
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            temporary_path = Path(temporary_name)

            with os.fdopen(
                file_descriptor,
                "w",
                encoding="utf-8",
                newline="\n",
            ) as temporary_file:
                file_descriptor = None
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, path)

        finally:
            if file_descriptor is not None:
                os.close(file_descriptor)

            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    @staticmethod
    def _load_json(
        path: Path,
        validator: Callable[..., dict[str, Any]],
        *,
        default_factory: Callable[[], dict[str, Any]],
        expected_account_id: str | None = None,
    ) -> dict[str, Any]:
        """Load and validate JSON without replacing invalid persisted data."""
        try:
            with path.open("r", encoding="utf-8") as source:
                state = json.load(source)

        except FileNotFoundError:
            return default_factory()

        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise StateStoreError(
                f"Unable to read state file '{path}': {exc}"
            ) from exc

        try:
            if expected_account_id is None:
                return validator(state)

            return validator(
                state,
                expected_account_id=expected_account_id,
            )

        except (ValueError, TypeError, KeyError) as exc:
            raise StateStoreError(
                f"Invalid persisted state in '{path}': {exc}"
            ) from exc

    def load_application_state(self) -> dict[str, Any]:
        """Load application state or return defaults if the file is absent."""
        return self._load_json(
            self.application_state_path,
            validate_application_state,
            default_factory=new_application_state,
        )

    def save_application_state(
        self,
        state: dict[str, Any],
    ) -> Path:
        """Validate and atomically save application state."""
        validated = validate_application_state(state)
        path = self.application_state_path

        self._atomic_write_json(path, validated)
        return path

    def load_account_state(
        self,
        account_id: str,
    ) -> dict[str, Any]:
        """Load account state or return defaults if the file is absent."""
        path = self.account_state_path(account_id)

        return self._load_json(
            path,
            validate_account_state,
            default_factory=lambda: new_account_state(account_id),
            expected_account_id=account_id,
        )

    def save_account_state(
        self,
        state: dict[str, Any],
    ) -> Path:
        """Validate and atomically save account state."""
        validated = validate_account_state(state)
        path = self.account_state_path(validated["account_id"])

        self._atomic_write_json(path, validated)
        return path
