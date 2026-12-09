"""Persisted configuration for up to six ordered account slots."""

import shutil

from core.state_models import new_account_state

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


def replace_account_profiles(store, roster, expected_names):
    """Replace village data for changed slots while retaining slot settings."""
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

    for slot, old in states.items():
        if slot not in changed:
            continue
        new = new_account_state(slot)
        new["settings"] = old["settings"]
        if slot in names:
            new["village_name"] = names[slot]
        state_path = store.account_state_path(slot)
        for item in state_path.parent.iterdir() if state_path.parent.exists() else ():
            if item == state_path:
                continue
            if item.is_dir() and not item.is_symlink():
                if item.resolve().parent != state_path.parent.resolve():
                    raise ValueError(f"Invalid profile artifact for {slot}: {item.name}")
                shutil.rmtree(item)
            else:
                item.unlink()
        store.save_account_state(new)
    store.save_application_state(application)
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
