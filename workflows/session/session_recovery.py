"""Home Village startup and game-restart recovery for one account session.

``main.py`` supplies the device callables and decides how the application ends.
Each recovery path keeps its own policy: startup and account checks pause the
Dashboard and try again, runtime recovery fails the session, and the resource
check restarts the game once without a delay.
"""

import logging
from datetime import datetime
from pathlib import Path

from core.runtime.lifecycle import (
    DonationScreenRecoveryRequired,
    LifecycleState,
    ScoutingLimitReached,
    ScreenRecoveryRequired,
    WorkflowCancelled,
)
from core.state.account_rotation import ACCOUNT_IDS
from workflows.account.account_switching import AccountVerificationRequired
from workflows.session.game_restart import build_verified_startup
from workflows.session.startup import StartupScreenUnverified


def verify_active_account(*, active_account, state_store, switcher, build_switcher):
    """Require the saved active village identity after a recovery relaunch.

    ``build_switcher`` makes a temporary verifier when the session has none.
    """
    if active_account not in ACCOUNT_IDS or state_store is None:
        return
    village_name = state_store.load_account_state(active_account).get("village_name")
    if not village_name:
        logging.info(
            "[RECOVERY] No registered village name for %s; "
            "relying on Home Village verification.",
            active_account,
        )
        return
    verifier = switcher
    if verifier is None:
        verifier = build_switcher()
        verifier.account_names = {active_account: village_name}
    elif active_account not in verifier.account_names:
        verifier.account_names[active_account] = village_name
    try:
        observed = verifier.verify_account((active_account,))
    except AccountVerificationRequired as exc:
        raise AccountVerificationRequired(
            "Could not verify the active account after recovery "
            f"({active_account}, {village_name})."
        ) from exc
    if observed != active_account:
        raise AccountVerificationRequired(
            f"Recovery loaded {observed}, expected {active_account} ({village_name})."
        )
    logging.info(
        "[RECOVERY] Active account verified after relaunch: %s (%s).",
        active_account, village_name,
    )


class SessionRecovery:
    """Start the game and restart it when a screen cannot be trusted."""

    def __init__(
        self, *, run_startup_once, prepare_recovery_attempt, run_game_recovery,
        verify_active_account, home_village_state, shutdown_event, lifecycle,
        screen_monitor, observe_screen, mark_camera_prepared, wait_if_paused,
        capture_frame, save_frame, screenshots_dir, requested_stop_reason,
        pause_event=None, keep_loaded_game=False, operation_progress_callback=None,
    ):
        self._run_startup_once = run_startup_once
        self._prepare_recovery_attempt = prepare_recovery_attempt
        self._run_game_recovery = run_game_recovery
        self._verify_active_account = verify_active_account
        self._home_village_state = home_village_state
        self._shutdown_event = shutdown_event
        self._lifecycle = lifecycle
        self._screen_monitor = screen_monitor
        self._observe_screen = observe_screen
        self._mark_camera_prepared = mark_camera_prepared
        self._wait_if_paused = wait_if_paused
        self._capture_frame = capture_frame
        self._save_frame = save_frame
        self._screenshots_dir = Path(screenshots_dir)
        self._requested_stop_reason = requested_stop_reason
        self._pause_event = pause_event
        self._keep_loaded_game = keep_loaded_game
        self._operation_progress_callback = operation_progress_callback
        # Set after a stuck donation dialog, for the rest of this session.
        self.donation_suspended = False

    def start(self):
        """Run the first startup, and recover if its screen cannot be verified."""
        try:
            return self._run_startup_once(reuse_foreground=True)
        except StartupScreenUnverified as exc:
            if self._pause_event is None and not self._keep_loaded_game:
                raise
            logging.warning(
                "[RECOVERY] Startup could not verify the current screen: %s", exc,
            )
            return self.recover_game_and_verify()

    def recover_game_and_verify(self, verify=None):
        """Restart until Home Village and ``verify`` pass, pausing between rounds.

        Returns the result of ``verify``, or the startup result without one.
        """
        startup = build_verified_startup(
            self._run_startup_once, home_village_state=self._home_village_state,
            verify=verify, return_verify_result=True,
        )
        screen_lost = False

        def attempt():
            nonlocal screen_lost
            try:
                return startup()
            except ScreenRecoveryRequired:
                screen_lost = True
                raise

        while True:
            result = self._recover(attempt)
            if result.cancelled:
                raise WorkflowCancelled(result.reason or "Recovery cancelled.")
            if result.success:
                if screen_lost:
                    # The lost screen latched the monitor, which would block
                    # gameplay although this later attempt was verified.
                    self._screen_monitor.acknowledge_recovery()
                    self._observe_screen(
                        "recognized", workflow="runtime_recovery",
                        operation="home_village_verified",
                        observed_screen=self._home_village_state,
                    )
                return result.startup_result
            self._pause_after_failure(
                result.reason or "Recovery could not verify the screen."
            )

    def recover_runtime_screen(self, exc):
        """Restart from a safe boundary and return to the same cycle."""
        if self._shutdown_event.is_set():
            raise WorkflowCancelled("Console Ctrl+C during screen recovery")

        if isinstance(exc, ScoutingLimitReached):
            self._screen_monitor.request_recovery(
                workflow="home_village",
                operation="scouting_limit",
                reason=str(exc),
            )
        if isinstance(exc, DonationScreenRecoveryRequired):
            return self._recover_donation_dialog(exc)

        if not self._screen_monitor.recovery_latched:
            self._screen_monitor.request_recovery(
                workflow="runtime", operation="workflow_verification", reason=str(exc),
            )

        logging.warning(
            "[RECOVERY] Recovering at a safe workflow boundary: %s", exc,
        )
        result = self._recover(self._startup_with_active_account())

        if result.cancelled:
            raise WorkflowCancelled(
                self._requested_stop_reason
                if self._shutdown_event.is_set()
                else result.reason or "Runtime recovery cancelled"
            )

        if not result.success:
            if self._lifecycle.state in {
                LifecycleState.STARTING,
                LifecycleState.READY,
                LifecycleState.RUNNING,
            }:
                self._lifecycle.transition(
                    LifecycleState.FAILED,
                    reason="Runtime screen recovery failed",
                )
            raise RuntimeError(result.reason or "Runtime screen recovery failed")

        self._report_recovery_completed()

        if self._shutdown_event.is_set():
            raise WorkflowCancelled("Console Ctrl+C after screen recovery")

        # Clear the monitor only after run_game_recovery has confirmed a
        # fresh startup and independent Home Village verification.
        self._screen_monitor.acknowledge_recovery()
        self._mark_camera_prepared()

        # The startup workflow's final MonitorResult was created before the
        # latch was cleared, so that immutable result still reports
        # recovery_required=True. Publish a new recognized result from the
        # Home Village verification that run_game_recovery just completed.
        self._observe_screen(
            "recognized",
            workflow="runtime_recovery",
            operation="home_village_verified",
            observed_screen=self._home_village_state,
            reason=(
                "Fresh startup completed and independent Home Village "
                "verification passed."
            ),
        )

        logging.warning(
            "[RECOVERY] Home Village verified. Resuming the saved cycle "
            "from its persisted checkpoint."
        )
        return True

    def recover_resource_check(self):
        """Restart once, without a delay, so unclear resources can be re-read."""
        result = self._recover(
            self._startup_with_active_account(),
            max_attempts=1,
            delay_min_seconds=0,
            delay_max_seconds=0,
        )
        if result.cancelled:
            raise WorkflowCancelled(
                result.reason or "Resource-check recovery cancelled."
            )
        if not result.success:
            raise RuntimeError(result.reason or "Resource-check recovery failed.")
        self._mark_camera_prepared()

    def _recover_donation_dialog(self, exc):
        logging.warning(
            "[RECOVERY] Relaunching after a stuck donation dialog: %s", exc,
        )
        self.recover_game_and_verify(self._verify_active_account)
        self.donation_suspended = True
        logging.warning(
            "[RECOVERY] Donations suspended for this account session. "
            "Resuming the saved attack slot."
        )
        self._report_recovery_completed()
        self._screen_monitor.acknowledge_recovery()
        self._mark_camera_prepared()
        self._observe_screen(
            "recognized", workflow="runtime_recovery",
            operation="home_village_verified",
            observed_screen=self._home_village_state,
        )
        return True

    def _recover(self, startup, **policy):
        return self._run_game_recovery(
            startup=startup,
            prepare=self._prepare_recovery_attempt,
            cancel_check=self._shutdown_event.is_set,
            logger=logging,
            **policy,
        )

    def _startup_with_active_account(self):
        # Account identity is part of the resume gate when the profile has
        # a registered village name. Legacy profiles without one still use
        # the independent Home Village verification.
        return build_verified_startup(
            self._run_startup_once, home_village_state=self._home_village_state,
            verify=self._verify_active_account,
        )

    def _report_recovery_completed(self):
        if self._operation_progress_callback is not None:
            self._operation_progress_callback("recovery_completed")

    def _pause_after_failure(self, reason):
        """Save the unresolved screen and pause, or raise without a Dashboard."""
        if self._pause_event is None:
            raise RuntimeError(reason)
        try:
            destination = (
                self._screenshots_dir / "recovery"
                / f"unverified_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
            )
            self._save_frame(self._capture_frame("recovery_unverified"), destination)
            logging.warning("[RECOVERY] Saved unresolved screen to %s", destination)
        except Exception:
            logging.exception("[RECOVERY] Could not save the unresolved screen.")
        self._pause_event.set()
        logging.warning("[RECOVERY] Dashboard paused: %s", reason)
        self._wait_if_paused()
