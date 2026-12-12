"""Display formatting for account profiles."""

from core.state.account_rotation import ACCOUNT_IDS


def editable_account_count(store, application):
    """Use the saved count or preserve access to previously visible slots."""
    count = application["shared_settings"].get("gui_account_count")
    if type(count) is int and 1 <= count <= len(ACCOUNT_IDS):
        return count
    for number, account in reversed(tuple(enumerate(ACCOUNT_IDS, 1))):
        path = store.account_state_path(account)
        if (account == application["last_active_account"] or path.is_file()
                or (path.parent / "switch_home_name.png").is_file()):
            return number
    return 1


def mask_village_name(name: str) -> str:
    if len(name) <= 2:
        return name
    return name[0] + "*" * (len(name) - 2) + name[-1]
