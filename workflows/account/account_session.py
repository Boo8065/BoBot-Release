"""Saved account-switch state and the startup switch decision for one session.

``main.py`` builds the switcher and passes in recovery and pause callbacks. It
also owns cancellation, so ``WorkflowCancelled`` is never handled here.
"""

import logging
from dataclasses import dataclass

from core.runtime.lifecycle import WorkflowCancelled
from core.state.account_rotation import ACCOUNT_IDS
from workflows.account.account_switching import AccountVerificationRequired


@dataclass(frozen=True)
class AccountSwitchStartup:
    """``switched`` means another account is loaded and the session must restart.

    Otherwise the active account is verified, and ``identities`` holds the slots
    that later switches may encounter.
    """

    switched: bool
    identities: tuple[str, ...] = ()


class AccountSwitchSession:
    """Keep saved switch state in step with what the switcher does in the game."""

    def __init__(
        self, *, switcher, state_store, application_state,
        recover_game_and_verify, reconcile_profiles, dashboard_status=None,
        worker_number=None,
    ):
        self.switcher = switcher
        self._state_store = state_store
        self._application_state = application_state
        self._recover_game_and_verify = recover_game_and_verify
        self._reconcile_profiles = reconcile_profiles
        self._dashboard_status = dashboard_status
        self._worker_number = worker_number
        self._config = application_state["shared_settings"].setdefault(
            "account_switching", {}
        )

    def load_account_names(self):
        self.switcher.account_names = {
            slot: name for slot in ACCOUNT_IDS
            if (name := self._state_store.load_account_state(slot).get("village_name"))
        }

    def record_switch(self, target):
        """Save the pending destination before its account row is tapped."""
        self._config.setdefault("accounts", {}).setdefault(target, False)
        self._config["pending"] = target
        self._state_store.save_application_state(self._application_state)
        if self._dashboard_status is not None:
            self._dashboard_status(None, {})

    def commit_switch(self, target):
        """Save a verified destination as the active account."""
        self._application_state["last_active_account"] = target
        # A start account picked in the Dashboard is for one start only. From here
        # the next start follows the last verified account.
        picks = self._application_state["shared_settings"].get("worker_start_accounts")
        if isinstance(picks, dict):
            picks.pop(str(self._worker_number), None)
        self._config.pop("pending", None)
        self._state_store.save_application_state(self._application_state)
        logging.info(
            "[ACCOUNT SWITCH] Verified %s; loading its saved settings and progress.",
            target,
        )

    def clear_pending(self):
        self._config.pop("pending", None)
        self._state_store.save_application_state(self._application_state)

    def switch_with_recovery(self, target, identity_accounts):
        """Switch once; if the result is unclear, relaunch and verify the target.

        A failure before any account row was tapped (for example, the game
        closed while the Switch ID list opened) leaves the current account
        loaded. The game is then restarted, the current account verified, and
        the switch tried once more.
        """
        try:
            self._switch_once(target, identity_accounts)
        except AccountVerificationRequired as exc:
            logging.warning(
                "[RECOVERY] Relaunching to verify pending switch to %s: %s",
                target, exc,
            )

            def verify_target():
                if self.switcher.verify_account(identity_accounts) != target:
                    raise AccountVerificationRequired(
                        f"Pending account {target} is still unverified."
                    )

            self._recover_game_and_verify(verify_target)

    def _switch_once(self, target, identity_accounts):
        tapped = False

        def before_account_tap():
            nonlocal tapped
            tapped = True
            self.record_switch(target)

        try:
            self.switcher.switch(
                target, identity_accounts=identity_accounts,
                before_account_tap=before_account_tap,
            )
        except (WorkflowCancelled, AccountVerificationRequired):
            raise
        except RuntimeError as exc:
            if tapped:
                raise
            current = self._application_state["last_active_account"]
            logging.warning(
                "[RECOVERY] Could not open the Switch ID list before any account "
                "was tapped; restarting the game, verifying %s, and retrying the "
                "switch to %s once: %s",
                current, target, exc,
            )
            candidates = tuple(dict.fromkeys((current, *identity_accounts)))

            def verify_current():
                observed = self.switcher.verify_account(candidates)
                if observed != current:
                    # A plain RuntimeError: a failed restart attempt, not an
                    # unclear switch to the target.
                    raise RuntimeError(
                        f"Expected {current} before retrying the switch to "
                        f"{target}; found {observed}."
                    )

            self._recover_game_and_verify(verify_current)
            self.switcher.switch(
                target, identity_accounts=identity_accounts,
                before_account_tap=lambda: self.record_switch(target),
            )

    def discover_accounts(self):
        """Read the Switch ID roster and sync the saved profiles to it."""
        roster = self.switcher.scan_roster(discover=True)
        updates = self._reconcile_profiles(self._state_store, roster)
        # Reconciliation saves its own copy of application state. Adopt the
        # rotation settings it wrote so later saves of this session's copy
        # (pending switch, commit, session end) do not overwrite them. Update the
        # accounts in place because the caller holds a reference to them.
        saved = self._state_store.load_application_state()["shared_settings"].get(
            "account_switching", {}
        )
        if "enabled" in saved:
            self._config["enabled"] = saved["enabled"]
        accounts = self._config.setdefault("accounts", {})
        accounts.clear()
        accounts.update(saved.get("accounts", {}))
        self.switcher.account_names = {
            slot: self._state_store.load_account_state(slot)["village_name"]
            for slot in roster
        }
        logging.info(
            "[ACCOUNT ROSTER] Verified %d Switch ID accounts. Profiles updated: %d.",
            len(roster), len(updates),
        )
        print("BOBOT_ACCOUNT_ROSTER_SYNC", flush=True)

    def verify_with_recovery(self, candidates):
        try:
            return self.switcher.verify_account(candidates)
        except AccountVerificationRequired:
            return self._recover_game_and_verify(
                lambda: self.switcher.verify_account(candidates)
            )


def run_account_switch_startup(
    session, *, state_store, account_state, active_account, startup_account,
    switching_enabled, switch_accounts, pending_switch, keep_loaded_game,
    wait_if_paused,
):
    """Finish any requested or pending switch, or verify the active account."""
    switcher = session.switcher
    session.load_account_names()

    if startup_account is not None:
        wait_if_paused()
        session.discover_accounts()
        if startup_account not in switcher.account_names:
            raise RuntimeError(
                f"The selected slot {startup_account} is absent from Switch ID."
            )
        switcher.validate_registration((startup_account,))
        logging.info(
            "[ACCOUNT SWITCH] Dashboard startup target is %s.", startup_account,
        )
        session.switch_with_recovery(startup_account, (startup_account,))
        session.commit_switch(startup_account)
        return AccountSwitchStartup(switched=True)

    if switching_enabled and not keep_loaded_game:
        session.discover_accounts()
        account_state["village_name"] = (
            state_store.load_account_state(active_account)["village_name"]
        )
    identities = tuple(dict.fromkeys(
        [active_account,
         *(account for account, enabled in switch_accounts.items() if enabled),
         *([pending_switch] if pending_switch is not None else [])]
    ))
    switcher.validate_registration(identities)
    observed_account = active_account
    if not keep_loaded_game or pending_switch is not None:
        observed_account = session.verify_with_recovery(
            (active_account, pending_switch) if pending_switch else (active_account,)
        )
    if pending_switch is not None:
        if observed_account == pending_switch:
            session.commit_switch(pending_switch)
            return AccountSwitchStartup(switched=True)
        if switching_enabled and switch_accounts.get(pending_switch):
            session.switch_with_recovery(pending_switch, identities)
            session.commit_switch(pending_switch)
            return AccountSwitchStartup(switched=True)
        session.clear_pending()
    if observed_account != active_account:
        raise RuntimeError("The loaded account differs from the saved active account.")
    return AccountSwitchStartup(switched=False, identities=identities)
