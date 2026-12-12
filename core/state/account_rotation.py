"""Persisted configuration for up to six ordered account slots."""

import json
import logging
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from core.state.state_models import (
    new_account_state,
    validate_account_state,
    validate_application_state,
)

ACCOUNT_IDS = tuple(f"account_{number}" for number in range(1, 7))


def verified_roster_names(roster):
    names = roster if isinstance(roster, dict) else {}
    if (
        not names or tuple(names) != ACCOUNT_IDS[:len(names)]
        or any(not isinstance(name, str) or not name.strip() for name in names.values())
        or len({name.casefold() for name in names.values()}) != len(names)
    ):
        raise ValueError("The Switch ID roster could not be verified in slot order.")
    return names


def reconcile_account_profiles(store, roster):
    """Save a verified roster and enable slots receiving a fresh profile."""
    recover_interrupted_profile_replacement(store)
    names = verified_roster_names(roster)
    application = store.load_application_state()
    states = {slot: store.load_account_state(slot) for slot in ACCOUNT_IDS}
    newly_registered = {
        slot for slot in names
        if states[slot].get("village_name") is None
    }
    defaults_changed = initialize_registered_account_defaults(
        application, names
    )

    # Slot enablement lives in shared application state, outside account
    # profile folders. If a user clears profiles for a fresh setup, old False
    # values can remain there; a newly identified village should start enabled.
    account_settings = application["shared_settings"]["account_switching"]["accounts"]
    for slot in newly_registered:
        if account_settings.get(slot) is not True:
            account_settings[slot] = True
            defaults_changed = True
    if len(names) >= 2 and len(newly_registered) == len(names):
        # A fresh roster after profile deletion starts a fresh rotation setup.
        # The old master value may survive in application_state.json.
        config = application["shared_settings"]["account_switching"]
        if config.get("enabled") is not True:
            config["enabled"] = True
            defaults_changed = True

    updates = []
    for slot in ACCOUNT_IDS[len(names):]:
        if states[slot].get("village_name"):
            raise ValueError(f"Switch ID is missing the saved village for {slot}. No account profiles were changed.")

    for slot, name in names.items():
        state = states[slot]
        saved = state.get("village_name")
        if saved is not None and saved.casefold() != name.casefold():
            raise ValueError(
                f"{slot} is saved as {saved!r}, but Switch ID shows {name!r}. "
                "No account profiles were changed."
            )
        if saved != name:
            state["village_name"] = name
            updates.append(state)

    for state in updates:
        store.save_account_state(state)
    if defaults_changed:
        store.save_application_state(application)
    return tuple(state["account_id"] for state in updates)


_REPLACEMENT_PREFIX = ".replacing-"
_REPLACEMENT_JOURNAL = "journal.json"
_REPLACEMENT_APPLICATION = "application_state.json"


def _write_replacement_journal(path, journal):
    """Atomically write the replacement journal next to the moved profiles."""
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(journal, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_replacement_journal(workspace):
    path = workspace / _REPLACEMENT_JOURNAL
    try:
        journal = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, ValueError) as exc:
        raise RuntimeError(
            "Could not read the interrupted profile replacement at "
            f"{workspace}: {exc}"
        ) from exc
    slots = journal.get("slots") if isinstance(journal, dict) else None
    existing = journal.get("existing") if isinstance(journal, dict) else None
    if (
        not isinstance(journal, dict)
        or journal.get("status") not in {"prepared", "committed", "rolled_back"}
        or not isinstance(slots, list) or not isinstance(existing, list)
        or any(slot not in ACCOUNT_IDS for slot in slots)
        or any(slot not in slots for slot in existing)
        or type(journal.get("application_backup")) is not bool
    ):
        raise RuntimeError(
            "The interrupted profile replacement journal at "
            f"{workspace} is invalid."
        )
    return journal


def _discard_replacement_workspace(workspace):
    try:
        shutil.rmtree(workspace)
    except OSError:
        logging.warning(
            "[ACCOUNT PROFILES] Could not remove %s. "
            "It will be removed on the next profile check.",
            workspace, exc_info=True,
        )


def _roll_back_profile_replacement(store, workspace, journal):
    """Restore the moved slot folders and application state, then drop the workspace."""
    root = store.profiles_root
    if journal is not None:
        for slot in journal["slots"]:
            current, moved = root / slot, workspace / slot
            if slot in journal["existing"]:
                if not moved.exists():
                    # Never moved aside: the original folder is still in place.
                    continue
                if current.exists():
                    shutil.rmtree(current)
                os.replace(moved, current)
            elif current.exists():
                # The slot had no folder before; remove the partly written one.
                shutil.rmtree(current)
        backup = workspace / _REPLACEMENT_APPLICATION
        if journal["application_backup"]:
            if backup.is_file():
                os.replace(backup, store.application_state_path)
        elif store.application_state_path.exists():
            store.application_state_path.unlink()
        # Everything is restored. If the workspace cannot be removed now, a
        # later recovery must not undo changes made after this point.
        try:
            _write_replacement_journal(
                workspace / _REPLACEMENT_JOURNAL,
                {**journal, "status": "rolled_back"},
            )
        except OSError:
            logging.warning(
                "[ACCOUNT PROFILES] Could not mark the replacement rolled back.",
                exc_info=True,
            )
    _discard_replacement_workspace(workspace)


def recover_interrupted_profile_replacement(store):
    """Finish or roll back a profile replacement that stopped partway.

    Returns True when an unfinished replacement was rolled back.
    """
    root = getattr(store, "profiles_root", None)
    if not isinstance(root, Path) or not root.is_dir():
        return False
    rolled_back = False
    for workspace in sorted(root.glob(_REPLACEMENT_PREFIX + "*")):
        if not workspace.is_dir() or workspace.is_symlink():
            continue
        journal = _read_replacement_journal(workspace)
        if journal is not None and journal["status"] != "prepared":
            # Already committed or rolled back; only cleanup was left.
            _discard_replacement_workspace(workspace)
            continue
        logging.warning(
            "[ACCOUNT PROFILES] Rolling back an interrupted profile replacement: %s",
            workspace,
        )
        _roll_back_profile_replacement(store, workspace, journal)
        rolled_back = True
    return rolled_back


def replace_account_profiles(store, roster, expected_names):
    """Replace village data for changed slots while retaining slot settings.

    Changed slot folders are moved aside under a journal before new profiles
    are written, so an error or crash partway leaves a replacement that is
    rolled back to the previous roster, never a mix of old and new slots.
    """
    recover_interrupted_profile_replacement(store)
    names = verified_roster_names(roster)
    states = {slot: store.load_account_state(slot) for slot in ACCOUNT_IDS}
    if {slot: state.get("village_name") for slot, state in states.items()} != expected_names:
        raise ValueError("Saved village names changed. Scan again before replacing profiles.")

    changed = []
    root = store.profiles_root.resolve()
    for slot, old in states.items():
        current, detected = old.get("village_name"), names.get(slot)
        if (current or "").casefold() != (detected or "").casefold():
            directory = store.account_state_path(slot).parent
            if directory.resolve() != root / slot or directory.is_symlink():
                raise ValueError(f"Invalid profile directory for {slot}.")
            changed.append(slot)

    application = store.load_application_state()
    config = application["shared_settings"].get("account_switching")
    if isinstance(config, dict):
        config["pending"] = None
        config["accounts"] = {slot: enabled for slot, enabled in config.get("accounts", {}).items()
                              if slot in names}
    if application["last_active_account"] not in names:
        application["last_active_account"] = next(iter(names))
    settings = application["shared_settings"]
    if settings.get("gui_start_account") not in names:
        settings.pop("gui_start_account", None)
    choices = settings.get("worker_start_accounts")
    if isinstance(choices, dict):
        settings["worker_start_accounts"] = {
            worker: slot for worker, slot in choices.items() if slot in names
        }

    # Build and validate everything before the first file moves.
    replacements = []
    for slot in changed:
        new = new_account_state(slot)
        new["settings"] = states[slot]["settings"]
        if slot in names:
            new["village_name"] = names[slot]
        replacements.append(validate_account_state(new))
    application = validate_application_state(application)

    profiles = store.profiles_root
    profiles.mkdir(parents=True, exist_ok=True)
    workspace = profiles / f"{_REPLACEMENT_PREFIX}{datetime.now():%Y%m%d_%H%M%S_%f}"
    workspace.mkdir()
    journal = {
        "status": "prepared",
        "slots": changed,
        "existing": [slot for slot in changed if (profiles / slot).exists()],
        "application_backup": store.application_state_path.is_file(),
    }
    try:
        if journal["application_backup"]:
            shutil.copy2(
                store.application_state_path,
                workspace / _REPLACEMENT_APPLICATION,
            )
        _write_replacement_journal(workspace / _REPLACEMENT_JOURNAL, journal)
    except BaseException:
        _discard_replacement_workspace(workspace)
        raise

    try:
        for slot in journal["existing"]:
            os.replace(profiles / slot, workspace / slot)
        for state in replacements:
            store.save_account_state(state)
        store.save_application_state(application)
    except BaseException:
        try:
            _roll_back_profile_replacement(store, workspace, journal)
        except Exception:
            logging.exception(
                "[ACCOUNT PROFILES] Rollback failed; "
                "it will be retried before profiles are used again."
            )
        raise

    # The new profiles and application state are saved. Mark the journal
    # committed so a leftover workspace is only cleaned up, never rolled back.
    journal["status"] = "committed"
    try:
        _write_replacement_journal(workspace / _REPLACEMENT_JOURNAL, journal)
    except OSError:
        logging.warning(
            "[ACCOUNT PROFILES] Could not mark the replacement committed.",
            exc_info=True,
        )
    _discard_replacement_workspace(workspace)
    return tuple(changed)


def account_switch_settings(application_state):
    config = application_state["shared_settings"].get("account_switching", {})
    if not isinstance(config, dict):
        raise ValueError("account_switching must be an object")
    accounts = config.get("accounts", {})
    enabled = config.get("enabled", False)
    pending = config.get("pending")
    if (
        type(enabled) is not bool or not isinstance(accounts, dict)
        or any(account not in ACCOUNT_IDS or type(value) is not bool
               for account, value in accounts.items())
        or (pending is not None and pending not in accounts)
        or ((enabled or pending is not None) and application_state["last_active_account"] not in ACCOUNT_IDS)
    ):
        raise ValueError("Invalid account switching settings")
    return enabled, accounts, pending


def initialize_registered_account_defaults(application_state, registered_accounts):
    """Enable newly registered slots and default rotation on for 2+ accounts.

    Explicit per-account or master-toggle choices are retained.
    """
    registered_set = set(registered_accounts)
    registered = tuple(
        account for account in ACCOUNT_IDS
        if account in registered_set
    )
    config = application_state["shared_settings"].setdefault(
        "account_switching", {}
    )
    if not isinstance(config, dict):
        raise ValueError("account_switching must be an object")
    accounts = config.setdefault("accounts", {})
    if not isinstance(accounts, dict):
        raise ValueError("account_switching.accounts must be an object")

    changed = False
    for account in registered:
        if account not in accounts:
            accounts[account] = True
            changed = True
    if len(registered) >= 2 and "enabled" not in config:
        config["enabled"] = True
        changed = True

    account_switch_settings(application_state)
    return changed


def next_account(current, accounts):
    """Use the Switch ID screen order and wrap after the last enabled row."""
    start = ACCOUNT_IDS.index(current)
    for offset in range(1, len(ACCOUNT_IDS)):
        candidate = ACCOUNT_IDS[(start + offset) % len(ACCOUNT_IDS)]
        if accounts.get(candidate) is True:
            return candidate
    return None
