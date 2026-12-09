import logging
import os
import random
import signal
import subprocess
import time
import uuid
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event

from core.account_rotation import ACCOUNT_IDS, account_switch_settings, next_account, reconcile_account_profiles
from core.device_io import run_adb_command
from core.device_safety import (
    require_device_interaction_enabled as require_device_interaction_enabled,
)
from core.game_recovery import run_game_recovery
from core.home_village_zoom import (
    send_builder_base_phase1_pinch_zoom_out as _send_builder_base_phase1_pinch_zoom_out,
    send_centered_pinch_zoom_in as _send_centered_pinch_zoom_in,
    send_centered_pinch_zoom_out as _send_centered_pinch_zoom_out,
)
from core.human_timing import human_pause, timing_range_from_env
from core.lifecycle import (
    DonationScreenRecoveryRequired,
    LifecycleManager,
    LifecycleState,
    ScoutingLimitReached,
    ScreenRecoveryRequired,
    WorkflowCancelled,
)
from core.pre_attack_gesture import run_pre_attack_gestures
from core.runtime_environment import (
    create_runtime_environment,
    initialize_runtime_environment,
)
from core.session_checkpoints import build_operation_progress_callback
from core.state_models import (
    DEFAULT_ATTACK_RANGES,
    DEFAULT_CYCLE_ATTACKS,
    DEFAULT_MAX_SCOUT_VILLAGES,
    MAX_CYCLE_ATTACKS,
)
from core.screen_state.coordinator import PostReturnScreenCoordinator, STAR_BONUS_REWARD_STATES
from core.screen_state.connection_lost import detect_connection_lost
from core.screen_monitor import ScreenMonitor
from core.screen_state.popup_handler import dismiss_home_village_popup
from core.screenshot import ScreenshotDebugSaver, ScreenshotManager
from core.screenshot_capture import (
    capture_screenshot_frame as capture_frame_from_adb,
)
from core.screenshot_capture import (
    save_screenshot_diagnostic,
)
from core.state_store import StateStore
from core.worker_storage import migrate_worker_one, worker_root, worker_session
from core.memu_switch_capture import capture_memu_switch_frame
from core.timing import WaitPolicy, wait_until
from version import BUILD_ID
from vision.attack_flow_detection import (
    detect_button_template,
    run_attack_button_sequence,
)
from vision.home_village_verification import verify_home_village
from vision.live_resource_validation import validate_live_resources
from vision.player_resource_hud import read_player_resource_hud
from vision.resource_collection_execution import (
    CollectionExecutionResult,
    build_one_per_resource_plan,
    execute_one_per_resource,
)
from vision.resource_detection import ResourceDetectionResult
from vision.resource_profile_store import save_player_resource_snapshot
from vision.star_bonus_detection import detect_star_bonus_screen
from workflows.account_switching import AccountSwitcher, AccountVerificationRequired
from workflows.attack_workflow import run_attack_workflow
from workflows.builder_base_callbacks import build_builder_base_runtime_callbacks
from workflows.builder_base_navigation import detect_home_village_combined, navigate_to_home_village
from workflows.builder_base_runtime import should_run_builder_base
from workflows.builder_base_workflow import run_builder_base_workflow
from workflows.battle_workflow import run_battle_workflow
from workflows.farming_cycle import (
    FarmingCycleResult,
    HOME_VILLAGE_VERIFICATION,
    evaluate_storage_completion,
    run_farming_cycle,
)
from workflows.home_village_callbacks import build_home_village_runtime_callbacks
from workflows.home_village_status import check_village_status
from workflows.clan_capital_collection import collect_clan_capital_gold
from workflows.runtime_screen_recovery import RuntimeScreenRecovery
from workflows.post_battle_rewards import handle_post_battle_rewards
from workflows.resources import run_resource_workflow
from workflows.star_bonus.manager import run_star_bonus_manager
from workflows.startup import (
    StartupScreenUnverified,
    run_startup_workflow,
    stop_game_process,
)

PROJECT_ROOT = Path(__file__).resolve().parent
WORKER_NUMBER = os.environ.get("BOBOT_WORKER_NUMBER", "1" if __name__ == "__main__" else "")
WORKER_DIR = worker_root(PROJECT_ROOT, int(WORKER_NUMBER)) if WORKER_NUMBER else None
RUNTIME_ENVIRONMENT = create_runtime_environment(
    PROJECT_ROOT,
    device_id=os.environ.get("BOBOT_DEVICE_ID", "emulator-5554"),
    worker_dir=WORKER_DIR,
)
PROJECT = RUNTIME_ENVIRONMENT.project_dir
ADB = RUNTIME_ENVIRONMENT.adb_path
DEVICE = RUNTIME_ENVIRONMENT.device_id
PACKAGE = RUNTIME_ENVIRONMENT.package_name
ACTIVITY = RUNTIME_ENVIRONMENT.activity_name
SCREENSHOTS = RUNTIME_ENVIRONMENT.screenshots_dir
LOGS = RUNTIME_ENVIRONMENT.logs_dir
send_builder_base_phase1_pinch_zoom_out = partial(_send_builder_base_phase1_pinch_zoom_out, device_id=DEVICE)
send_centered_pinch_zoom_in = partial(_send_centered_pinch_zoom_in, device_id=DEVICE)
send_centered_pinch_zoom_out = partial(_send_centered_pinch_zoom_out, device_id=DEVICE)


def initialize_runtime():
    """Create runtime output folders and configure process logging."""
    initialize_runtime_environment(SCREENSHOTS, LOGS)


def adb(*args, timeout=10):
    return run_adb_command(
        ADB,
        DEVICE,
        *args,
        timeout=timeout,
        runner=subprocess.run,
    )


def capture_screenshot(label="screen"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    remote = "/sdcard/bobot_screen.png"
    local = SCREENSHOTS / f"{label}_{timestamp}.png"

    adb("shell", "screencap", "-p", remote)
    adb("pull", remote, str(local))

    if not local.is_file() or local.stat().st_size == 0:
        raise RuntimeError("Screenshot was not saved correctly")

    logging.info("[RECOVERY] Screenshot saved: %s", local)
    return local


def capture_screenshot_frame(label="screen", timeout_seconds=10):
    """Capture a screenshot in RAM; label is accepted for callback compatibility."""
    del label
    return capture_frame_from_adb(str(ADB), DEVICE, timeout_seconds)


def classify_startup_reward_screen(frame):
    """Classify supported Star Bonus startup reward screens."""
    if os.environ.get("BOBOT_STARTUP_DIAGNOSTICS") == "1":
        shape = getattr(frame, "shape", None)
        dtype = getattr(frame, "dtype", None)
        flags = getattr(frame, "flags", None)
        contiguous = (
            getattr(flags, "c_contiguous", None)
            if flags is not None
            else None
        )

        logging.info(
            "[STARTUP DIAGNOSTIC] Frame shape=%s dtype=%s contiguous=%s",
            shape,
            dtype,
            contiguous,
        )

        template_dir = PROJECT / "assets" / "star_bonus"

        for state, filename in (
            ("FIRST_CHEST", "first_chest.png"),
            ("SECOND_CHEST", "second_chest.png"),
        ):
            template_path = template_dir / filename

            match = detect_button_template(
                frame,
                template_path,
                threshold=0.80,
            )

            logging.info(
                "[STARTUP DIAGNOSTIC] %s found=%s score=%.4f "
                "center=%s reason=%s",
                state,
                match.found,
                match.score,
                match.center,
                match.reason,
            )
        frame_number = (
            getattr(classify_startup_reward_screen, "_frame_count", 0) + 1
        )
        classify_startup_reward_screen._frame_count = frame_number

        if frame_number <= 3:
            diagnostic_path = (
                PROJECT
                / "screenshots"
                / "diagnostics"
                / f"startup_preflight_{frame_number}.png"
            )
            saved_path = save_screenshot_diagnostic(
                frame,
                diagnostic_path,
            )
            logging.info(
                "[STARTUP DIAGNOSTIC] Preflight frame %d saved: %s",
                frame_number,
                saved_path,
            )

    result = PostReturnScreenCoordinator(
        project_dir=PROJECT,
        verify_home_village=lambda: None,
        log=lambda message: logging.info("%s", message),
    ).classify_reward_screen(frame)

    if os.environ.get("BOBOT_STARTUP_DIAGNOSTICS") == "1":
        logging.info(
            "[STARTUP DIAGNOSTIC] Final classification: "
            "state=%s source=%s score=%.3f reason=%s",
            result.state,
            result.source,
            result.score,
            result.reason,
        )

    return result


def connected():
    require_device_interaction_enabled("ADB device discovery")
    result = subprocess.run(
        [str(ADB), "devices"],
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return any(
        line.split()[:2] == [DEVICE, "device"]
        for line in result.stdout.splitlines()
    )


def foreground_activity(timeout=10):
    # wait_until passes its remaining budget here.
    timeout = min(float(timeout), 10.0)
    if timeout <= 0:
        return ""

    result = adb(
        "shell", "dumpsys", "activity", "activities",
        timeout=timeout,
    ).stdout

    # Only inspect Android's explicit resumed/top-resumed activity lines.
    for line in result.splitlines():
        if ("mResumedActivity" in line
                or "topResumedActivity" in line):
            if PACKAGE in line:
                return line.strip()

    return ""


def require_home_village_verified(hv_result):
    """Fail closed unless Home Village has been positively verified."""
    if hv_result.state != "HOME_VILLAGE_CANDIDATE":
        logging.error(
            "[STOP] Home Village was not positively verified. "
            "No gameplay actions will be issued."
        )
        raise RuntimeError(
            "Home Village verification failed: " + hv_result.reason
        )



def report_daily_activity_status(hv_result):
    """Report Star Bonus status from the verified Home Village screenshot."""
    logging.info(
        "[DAILY ACTIVITIES] Checking daily activity status..."
    )

    screenshot_source = getattr(hv_result, "screenshot_frame", None)
    if screenshot_source is None:
        screenshot_source = getattr(hv_result, "screenshot_path", None)

    star_bonus_status = "UNKNOWN"

    if screenshot_source is not None and not (
        isinstance(screenshot_source, str) and not screenshot_source
    ):
        try:
            star_bonus = detect_star_bonus_screen(
                screenshot_source,
                PROJECT,
                home_village_verified=True,
            )

            star_bonus_status_map = {
                "NOT_FULL": "AVAILABLE",
                "FULL": "COMPLETED",
            }

            star_bonus_status = star_bonus_status_map.get(
                star_bonus.state,
                "UNKNOWN",
            )

        except Exception:
            logging.exception(
                "[STAR BONUS] Status detection failed."
            )

    logging.info(
        "[STAR BONUS] Status: %s",
        star_bonus_status,
    )

    logging.info(
        "[DAILY ACTIVITIES] Status check completed."
    )

    return {
        "star_bonus": star_bonus_status,
    }


def verify_home_village_for_star_bonus(capture_frame_fn=None, on_unknown=None):
    """Return a positively verified Home Village result for Star Bonus."""
    if capture_frame_fn is None:
        def capture_frame_fn(timeout):
            return capture_screenshot_frame(
                "hv_verify", timeout_seconds=timeout
            )
    result = verify_home_village(
        str(ADB),
        DEVICE,
        SCREENSHOTS,
        timeout_seconds=10,
        poll_interval_seconds=1,
        settle_seconds=0.5,
        on_log=lambda message: logging.info("%s", message),
        capture_frame_fn=capture_frame_fn,
    )
    if (
        result.state != "HOME_VILLAGE_CANDIDATE"
        and on_unknown is not None
    ):
        recovered_result = on_unknown(result)
        if recovered_result is not None:
            result = recovered_result

    require_home_village_verified(result)
    report_daily_activity_status(result)
    return result


def resolve_post_return_screen(
    screenshot,
    *,
    capture_frame_fn=None,
    observe_screen=None,
    on_unknown=None,
):
    """Resolve post-return screens and report the final classification."""

    coordinator = PostReturnScreenCoordinator(
        project_dir=PROJECT,
        verify_home_village=lambda: verify_home_village_for_star_bonus(
            capture_frame_fn=capture_frame_fn,
            on_unknown=on_unknown,
        ),
        log=lambda message: logging.info("%s", message),
    )

    def report_final_result(result):
        if observe_screen is None:
            return

        state = str(getattr(result, "state", "UNKNOWN"))
        reason = str(getattr(result, "reason", "No classification reason supplied."))
        recognized_states = {
            "FIRST_CHEST",
            "SECOND_CHEST",
            "REWARD_SCREEN",
            "HOME_VILLAGE_CANDIDATE",
        }
        recognized = state in recognized_states

        observe_screen(
            "recognized" if recognized else "unknown",
            workflow="farming",
            operation="post_return_resolution",
            observed_screen=state if recognized else None,
            reason=reason,
        )

    # Star Bonus always has priority.
    reward_result = coordinator.classify_reward_screen(screenshot)

    # NO_REWARD_SCREEN is an intermediate result, not a screen incident.
    if reward_result.state != "NO_REWARD_SCREEN":
        report_final_result(reward_result)
        return reward_result

    result = coordinator.resolve(screenshot)
    report_final_result(result)
    return result

def _complete_shutdown(shutdown_event, lifecycle, reason):
    """Complete a requested shutdown at a safe workflow boundary."""
    if not lifecycle.shutdown_requested:
        lifecycle.request_shutdown(reason=reason)

    if lifecycle.state is LifecycleState.STOP_REQUESTED:
        lifecycle.transition(
            LifecycleState.STOPPING,
            reason="Safe shutdown boundary reached",
        )
        lifecycle.transition(
            LifecycleState.STOPPED,
            reason="Application shutdown completed",
        )

    logging.info("[SHUTDOWN] Completed. Reason: %s", reason)
    return 0


_ACCOUNT_SWITCHED = object()


def _run_application(
    *,
    shutdown_event,
    lifecycle,
    operation_progress_callback=None,
    account_state=None,
    state_store=None,
    application_state=None,
    keep_loaded_game=False,
    pause_event=None,
    startup_account=None,
    dashboard_status=None,
):
    initialize_runtime()
    requested_stop_reason = "Dashboard Stop" if pause_event is not None else "Console Ctrl+C"

    if os.environ.get("BOBOT_ENABLE_DEVICE_INTERACTION") != "1":
        logging.warning(
            "[SAFETY] Device interaction disabled. "
            "Set BOBOT_ENABLE_DEVICE_INTERACTION=1 to enable emulator operations."
        )
        return 0

    switching_enabled, switch_accounts, pending_switch = (
        account_switch_settings(application_state)
        if application_state is not None else (False, {}, None)
    )
    account_verified = keep_loaded_game
    screen_monitor = ScreenMonitor(
        log=lambda message: logging.warning("%s", message),
    )
    screenshot_debug_saver = ScreenshotDebugSaver(logger=logging)
    runtime_screen_recovery = RuntimeScreenRecovery(
        screen_monitor=screen_monitor,
        verify_home_village=verify_home_village,
        adb_path=ADB,
        device=DEVICE,
        screenshots_dir=SCREENSHOTS,
        screenshot_debug_saver=screenshot_debug_saver,
        shutdown_event=shutdown_event,
        home_village_state=HOME_VILLAGE_VERIFICATION,
        logger=logging,
        sleep=time.sleep,
    )
    observe_startup_screen = runtime_screen_recovery.observe
    def wait_if_paused():
        if pause_event is not None and pause_event.is_set():
            logging.info("[WORKER] Paused at a safe boundary.")
            while pause_event.is_set() and not shutdown_event.wait(0.25):
                pass
            if shutdown_event.is_set():
                raise WorkflowCancelled("Stop requested while paused.")
            logging.info("[WORKER] Resumed.")

    def require_gameplay_allowed(operation):
        if operation in {"new attack", "Builder Base visit"}:
            wait_if_paused()
        runtime_screen_recovery.require_gameplay_allowed(operation)
    request_runtime_home_village_recovery = (
        runtime_screen_recovery.request_home_village_recovery
    )

    def handle_startup_rewards(startup_screen, startup_frame):
        """Resolve a positively identified Star Bonus startup reward."""
        if (startup_account is not None or switching_enabled or pending_switch is not None) and not account_verified:
            raise RuntimeError(
                "Clear the startup reward screen so BoBot can verify the active account."
            )
        state = str(getattr(startup_screen, "state", "UNKNOWN"))

        return handle_post_battle_rewards(
            project_dir=PROJECT,
            screenshot_path=startup_frame,
            initial_state=state,
            tap=lambda x, y: adb(
                "shell", "input", "tap", str(x), str(y)
            ),
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            verify_home_village=lambda: verify_home_village_for_star_bonus(
                capture_frame_fn=lambda timeout: capture_screenshot_frame(
                    "startup_reward_hv_verify",
                    timeout_seconds=timeout,
                )
            ),
            sleep=time.sleep,
            log=lambda message: logging.info("%s", message),
        )

    def handle_startup_popup(frame, remaining, capture_frame):
        return dismiss_home_village_popup(
            frame,
            project_dir=PROJECT,
            capture_screenshot_frame=capture_frame,
            tap=lambda x, y: adb(
                "shell",
                "input",
                "tap",
                str(x),
                str(y),
            ),
            cancel_check=shutdown_event.is_set,
            log=logging.info,
        )

    def prepare_recovery_attempt():
        """Stop the game before a recovery attempt.

        Diagnostic evidence is captured by the recovery cause that needs it:
        continuous runtime UNKNOWN saves its retained frame at the 60-second
        threshold. This preparation callback is also used for persisted
        interrupted-operation recovery, so it must not capture or save a
        screen-uncertainty screenshot.
        """
        stop_game_process(
            package=PACKAGE,
            adb=adb,
            WaitPolicy=WaitPolicy,
            wait_until=wait_until,
            logger=logging,
            cancel_check=shutdown_event.is_set,
        )

    def try_startup_builder_base_return():
        result = navigate_to_home_village(
            capture_frame_fn=lambda timeout: capture_screenshot_frame(
                "startup_builder_base_return", timeout_seconds=timeout,
            ),
            tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y)),
            zoom_out=send_centered_pinch_zoom_out,
            adb_command=adb,
            project_dir=PROJECT,
            cancel_check=shutdown_event.is_set,
            stage_timeout_seconds=5,
            collect_extras=False,
            memu_return_boat_fallback=os.environ.get("BOBOT_EMULATOR_VENDOR") == "MEmu",
            sleep=time.sleep,
            logger=logging,
        )
        if result.status == "cancelled":
            raise WorkflowCancelled(result.reason)
        logging.info("[STARTUP] Builder Base fallback: %s", result.reason)
        return result.completed

    def run_startup_once(skip_force_stop=False, reuse_foreground=False):
        return run_startup_workflow(
            adb_path=ADB,
            device=DEVICE,
            package=PACKAGE,
            activity=ACTIVITY,
            screenshots=SCREENSHOTS,
            adb=adb,
            connected=connected,
            WaitPolicy=WaitPolicy,
            wait_until=wait_until,
            foreground_activity=foreground_activity,
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            classify_startup_screen=classify_startup_reward_screen,
            detect_home_village_candidate=detect_home_village_combined,
            handle_startup_rewards=handle_startup_rewards,
            handle_startup_popup=handle_startup_popup,
            verify_home_village=verify_home_village,
            require_home_village_verified=require_home_village_verified,
            timing_range_from_env=timing_range_from_env,
            human_pause=human_pause,
            send_centered_pinch_zoom_out=send_centered_pinch_zoom_out,
            sleep=time.sleep,
            monotonic=time.monotonic,
            logger=logging,
            cancel_check=shutdown_event.is_set,
            observe_screen=observe_startup_screen,
            skip_force_stop=skip_force_stop,
            reuse_foreground=reuse_foreground,
            try_builder_base_return=try_startup_builder_base_return,
        )

    def pause_failed_recovery(reason):
        if pause_event is None:
            raise RuntimeError(reason)
        try:
            destination = SCREENSHOTS / "recovery" / f"unverified_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
            save_screenshot_diagnostic(capture_screenshot_frame("recovery_unverified"), destination)
            logging.warning("[RECOVERY] Saved unresolved screen to %s", destination)
        except Exception:
            logging.exception("[RECOVERY] Could not save the unresolved screen.")
        pause_event.set()
        logging.warning("[RECOVERY] Dashboard paused: %s", reason)
        wait_if_paused()

    def recover_game_and_verify(verify=None):
        def startup():
            result = run_startup_once(skip_force_stop=True)
            if getattr(result, "state", None) != HOME_VILLAGE_VERIFICATION:
                raise RuntimeError("Clash of Clans reopened without a verified Home Village.")
            return result if verify is None else verify()

        while True:
            result = run_game_recovery(
                startup=startup, prepare=prepare_recovery_attempt,
                cancel_check=shutdown_event.is_set, logger=logging,
            )
            if result.cancelled:
                raise WorkflowCancelled(result.reason or "Recovery cancelled.")
            if result.success:
                return result.startup_result
            pause_failed_recovery(result.reason or "Recovery could not verify the screen.")

    try:
        try:
            startup_result = run_startup_once(reuse_foreground=True)
        except StartupScreenUnverified as exc:
            if pause_event is None and not keep_loaded_game:
                raise
            logging.warning("[RECOVERY] Startup could not verify the current screen: %s", exc)
            startup_result = recover_game_and_verify()
    except WorkflowCancelled:
        reason = (
            requested_stop_reason
            if shutdown_event.is_set()
            else "Startup cancelled"
        )
        return _complete_shutdown(
            shutdown_event, lifecycle, reason
        )
    except Exception:
        if lifecycle.state in {
            LifecycleState.STARTING,
            LifecycleState.READY,
            LifecycleState.RUNNING,
        }:
            lifecycle.transition(
                LifecycleState.FAILED,
                reason="Startup failed",
            )
        raise

    if shutdown_event.is_set():
        return _complete_shutdown(
            shutdown_event, lifecycle, requested_stop_reason
        )

    if operation_progress_callback is not None:
        operation_progress_callback("recovery_completed")

    # The fresh-startup gate above positively verified Home Village. If the
    # previous Home attack was left open, its slot is already persisted as
    # used; close only the in-flight marker and never replay that attack.
    if startup_account is None and isinstance(account_state, dict):
        cycle_progress = account_state.get("cycle_progress")
        if (
            isinstance(cycle_progress, dict)
            and cycle_progress.get("home_attack_in_progress") is True
        ):
            cycle_progress["home_attack_in_progress"] = False
            if state_store is not None:
                state_store.save_account_state(account_state)
            logging.warning(
                "[CYCLE RESUME] Home Village verified; "
                "the interrupted Home attack remains counted as used."
            )

    if os.environ.get("BOBOT_STARTUP_ONLY") == "1":
        logging.warning(
            "[STARTUP ONLY] Startup and Home Village verification "
            "completed successfully. Skipping daily activities, "
            "resource collection, scouting, and attack workflows."
        )
        return _complete_shutdown(
            shutdown_event,
            lifecycle,
            "Startup-only verification completed",
        )
    
    lifecycle.transition(
        LifecycleState.READY,
        reason="Startup and Home Village verification completed",
    )
    lifecycle.transition(
        LifecycleState.RUNNING,
        reason="Application workflow started",
    )


    if startup_account is None:
        report_daily_activity_status(startup_result)

    # Reuse the diagnostic saver initialized before recovery callbacks.

    def manager_capture_source(label="screen", timeout_seconds=10):
        if timeout_seconds == 10:
            return capture_screenshot_frame(label)
        return capture_screenshot_frame(
            label, timeout_seconds=timeout_seconds
        )

    screenshot_manager = ScreenshotManager(
        manager_capture_source,
        debug_saver=screenshot_debug_saver,
    )

    def managed_capture_screenshot_frame(
        label="screen", timeout_seconds=10
    ):
        frame = screenshot_manager.capture(
            label, timeout_seconds=timeout_seconds
        )
        connection_lost = detect_connection_lost(
            frame,
            project_dir=PROJECT,
        )
        if connection_lost.error:
            logging.error(
                "[CONNECTION LOST] Dialog detector unavailable: %s",
                connection_lost.reason,
            )
        elif connection_lost.found:
            reason = (
                "Connection Lost dialog positively identified: "
                f"heading={connection_lost.header_score:.3f}, "
                f"Try Again={connection_lost.button_score:.3f}."
            )
            logging.error("[CONNECTION LOST] %s", reason)
            screen_monitor.request_recovery(
                workflow="runtime",
                operation=label,
                reason=reason,
            )
            raise ScreenRecoveryRequired(reason)
        return frame

    switcher = None
    if application_state is not None:
        if startup_account is not None or switching_enabled or pending_switch is not None or (
            pause_event is not None and keep_loaded_game
        ):
            active_account = application_state["last_active_account"]
            switch_config = application_state["shared_settings"].setdefault("account_switching", {})

            def verify_switch_home():
                popup_tapped = False

                def tap_switch_popup(x, y):
                    nonlocal popup_tapped
                    popup_tapped = True
                    adb("shell", "input", "tap", str(x), str(y))

                def capture_switch_home(timeout):
                    if shutdown_event.is_set():
                        raise WorkflowCancelled("Account switch verification cancelled.")
                    deadline = time.monotonic() + timeout
                    frame = managed_capture_screenshot_frame(
                        "account_switch_home", timeout_seconds=timeout,
                    )
                    if popup_tapped or deadline - time.monotonic() <= 0.75:
                        return frame
                    if classify_startup_reward_screen(frame).state in STAR_BONUS_REWARD_STATES:
                        return frame

                    def capture_popup_check(label):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(["adb", "screencap"], timeout)
                        return managed_capture_screenshot_frame(label, timeout_seconds=remaining)

                    popup = dismiss_home_village_popup(
                        frame, project_dir=PROJECT, capture_screenshot_frame=capture_popup_check,
                        tap=tap_switch_popup, cancel_check=shutdown_event.is_set, log=logging.info,
                    )
                    return popup.verification_frame if popup.dismissed else frame

                for _ in range(4):
                    if shutdown_event.is_set():
                        raise WorkflowCancelled("Account switch verification cancelled.")
                    verification = verify_home_village(
                        str(ADB), DEVICE, SCREENSHOTS, on_log=logging.info,
                        capture_frame_fn=capture_switch_home,
                    )
                    if verification.state == HOME_VILLAGE_VERIFICATION:
                        return
                require_home_village_verified(verification)

            memu_window = os.environ.get("BOBOT_MEMU_SWITCH_WINDOW")
            switcher = AccountSwitcher(
                project_dir=PROJECT,
                profiles_root=state_store.profiles_root,
                screenshots_dir=SCREENSHOTS,
                capture=managed_capture_screenshot_frame,
                tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y)),
                swipe_up=lambda: adb("shell", "input", "swipe", "1200", "780", "1200", "410", "500"),
                verify_home=verify_switch_home,
                cancel_check=shutdown_event.is_set,
                capture_switch_list=partial(capture_memu_switch_frame, memu_window) if memu_window else None,
            )

            def record_switch(target):
                switch_config.setdefault("accounts", {}).setdefault(target, False)
                switch_config["pending"] = target
                state_store.save_application_state(application_state)
                if dashboard_status is not None:
                    dashboard_status(None, {})

            def commit_switch(target):
                application_state["last_active_account"] = target
                switch_config.pop("pending", None)
                state_store.save_application_state(application_state)
                logging.info("[ACCOUNT SWITCH] Verified %s; loading its saved settings and progress.", target)

            def switch_with_recovery(target, identity_accounts):
                try:
                    switcher.switch(
                        target, identity_accounts=identity_accounts,
                        before_account_tap=lambda: record_switch(target),
                    )
                except AccountVerificationRequired as exc:
                    logging.warning("[RECOVERY] Relaunching to verify pending switch to %s: %s", target, exc)

                    def verify_target():
                        if switcher.verify_account(identity_accounts) != target:
                            raise AccountVerificationRequired(f"Pending account {target} is still unverified.")

                    recover_game_and_verify(verify_target)

            try:
                switcher.account_names = {
                    slot: name for slot in ACCOUNT_IDS
                    if (name := state_store.load_account_state(slot).get("village_name"))
                }

                def discover_accounts():
                    roster = switcher.scan_roster(discover=True)
                    updates = reconcile_account_profiles(state_store, roster)
                    switcher.account_names = {
                        slot: state_store.load_account_state(slot)["village_name"] for slot in roster
                    }
                    logging.info(
                        "[ACCOUNT ROSTER] Verified %d Switch ID accounts. Profiles updated: %d.",
                        len(roster), len(updates),
                    )
                    print("BOBOT_ACCOUNT_ROSTER_SYNC", flush=True)

                if startup_account is not None:
                    wait_if_paused()
                    discover_accounts()
                    if startup_account not in switcher.account_names:
                        raise RuntimeError(f"The selected slot {startup_account} is absent from Switch ID.")
                    switcher.validate_registration((startup_account,))
                    logging.info("[ACCOUNT SWITCH] Dashboard startup target is %s.", startup_account)
                    switch_with_recovery(startup_account, (startup_account,))
                    commit_switch(startup_account)
                    return _ACCOUNT_SWITCHED
                if switching_enabled and not keep_loaded_game:
                    discover_accounts()
                    account_state["village_name"] = state_store.load_account_state(active_account)["village_name"]
                identities = tuple(dict.fromkeys(
                    [active_account, *(account for account, enabled in switch_accounts.items() if enabled),
                     *([pending_switch] if pending_switch is not None else [])]
                ))
                switcher.validate_registration(identities)
                observed_account = active_account
                if not keep_loaded_game or pending_switch is not None:
                    candidates = (active_account, pending_switch) if pending_switch else (active_account,)
                    try:
                        observed_account = switcher.verify_account(candidates)
                    except AccountVerificationRequired:
                        observed_account = recover_game_and_verify(
                            lambda: switcher.verify_account(candidates)
                        )
                if pending_switch is not None:
                    if observed_account == pending_switch:
                        commit_switch(pending_switch)
                        return _ACCOUNT_SWITCHED
                    if switching_enabled and switch_accounts.get(pending_switch):
                        switch_with_recovery(pending_switch, identities)
                        commit_switch(pending_switch)
                        return _ACCOUNT_SWITCHED
                    switch_config.pop("pending", None)
                    state_store.save_application_state(application_state)
                if observed_account != active_account:
                    raise RuntimeError("The loaded account differs from the saved active account.")
                account_verified = True
            except WorkflowCancelled:
                if shutdown_event.is_set():
                    return _complete_shutdown(shutdown_event, lifecycle, requested_stop_reason)
                raise

    def save_scouting_diagnostic(frame, reason):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destination = (
            SCREENSHOTS
            / "scouting_diagnostics"
            / f"scouting_failure_{timestamp}.png"
        )
        return screenshot_debug_saver.save(
            frame,
            destination,
            reason=reason,
        )

    def managed_verify_home_village_for_star_bonus(inspect_frame=None):
        def capture_for_verification(timeout):
            frame = managed_capture_screenshot_frame("hv_verify", timeout_seconds=timeout)
            if inspect_frame is not None:
                inspect_frame(frame)
            return frame

        return verify_home_village_for_star_bonus(
            capture_frame_fn=capture_for_verification,
            on_unknown=lambda result: request_runtime_home_village_recovery(
                result,
                workflow="star_bonus",
                operation="home_village_verification",
                capture_frame_fn=capture_for_verification,
            ),
        )

    reward_detector = PostReturnScreenCoordinator(project_dir=PROJECT, verify_home_village=lambda: None)

    def managed_resolve_post_return_screen(screenshot):
        class RewardAppeared(Exception):
            def __init__(self, screen):
                self.screen = screen

        popup_tapped = False

        def tap_post_return_popup(x, y):
            nonlocal popup_tapped
            popup_tapped = True
            adb("shell", "input", "tap", str(x), str(y))

        def check_post_return_popup(frame, capture_fresh):
            if popup_tapped:
                return frame
            result = dismiss_home_village_popup(
                frame,
                project_dir=PROJECT,
                capture_screenshot_frame=capture_fresh,
                tap=tap_post_return_popup,
                cancel_check=shutdown_event.is_set,
                log=logging.info,
            )
            if result.dismissed:
                return result.verification_frame
            return frame

        def capture_post_return_frame(timeout):
            deadline = time.monotonic() + timeout
            try:
                frame = managed_capture_screenshot_frame(
                    "hv_verify", timeout_seconds=timeout
                )
            except Exception as exc:
                observe_startup_screen(
                    "capture_failed",
                    workflow="farming",
                    operation="post_return_resolution",
                    reason=f"Home Village verification capture failed: {exc}",
                )
                raise
            reward = reward_detector.classify_reward_screen(frame)
            if reward.state in STAR_BONUS_REWARD_STATES:
                raise RewardAppeared(reward)
            remaining = deadline - time.monotonic()
            if remaining > 0.75:
                updated = check_post_return_popup(
                    frame, lambda label: managed_capture_screenshot_frame(
                        label, timeout_seconds=max(0.001, deadline - time.monotonic()),
                    ),
                )
                if updated is not frame:
                    reward = reward_detector.classify_reward_screen(updated)
                    if reward.state in STAR_BONUS_REWARD_STATES:
                        raise RewardAppeared(reward)
                    return updated
            return frame

        try:
            reward = reward_detector.classify_reward_screen(screenshot)
            if reward.state == "NO_REWARD_SCREEN":
                screenshot = check_post_return_popup(screenshot, managed_capture_screenshot_frame)
            return resolve_post_return_screen(
                screenshot,
                capture_frame_fn=capture_post_return_frame,
                observe_screen=observe_startup_screen,
                on_unknown=lambda result: request_runtime_home_village_recovery(
                    result,
                    workflow="farming",
                    operation="post_return_home_village_verification",
                    capture_frame_fn=capture_post_return_frame,
                ),
            )
        except RewardAppeared as found:
            observe_startup_screen(
                "recognized", workflow="farming", operation="post_return_resolution",
                observed_screen=found.screen.state, reason=found.screen.reason,
            )
            return found.screen

    def handle_late_reward():
        frame = managed_capture_screenshot_frame("pre_collection_reward_check")
        reward = reward_detector.classify_reward_screen(frame)
        if reward.state not in STAR_BONUS_REWARD_STATES:
            return
        logging.info("[POST-BATTLE REWARDS] %s appeared before resource actions.", reward.state)
        try:
            handle_startup_rewards(reward, frame)
        except WorkflowCancelled:
            raise
        except RuntimeError as exc:
            raise ScreenRecoveryRequired(f"Late post-battle reward could not be resolved: {exc}") from exc

    if shutdown_event.is_set():
        return _complete_shutdown(
            shutdown_event, lifecycle, requested_stop_reason
        )

    account_settings = (
        account_state.get("settings", {})
        if isinstance(account_state, dict)
        and isinstance(account_state.get("settings"), dict)
        else {}
    )
    account_modules = account_settings.get("modules", {})
    use_account_settings = switching_enabled or pause_event is not None
    if use_account_settings or account_settings.get("use_saved_attack_profile", False):
        os.environ["BOBOT_ATTACK_PROFILE"] = account_settings["attack_profile"]
        logging.info("[ACCOUNT SETTINGS] Using saved army profile %s.", account_settings["attack_profile"])
    if use_account_settings or account_settings.get("use_saved_loot_thresholds", False):
        thresholds = account_settings["loot_thresholds"]
        for resource, threshold in thresholds.items():
            os.environ[f"BOBOT_{resource.upper()}_THRESHOLD"] = str(threshold)
        logging.info("[ACCOUNT SETTINGS] Using saved loot thresholds %s.", thresholds)
    os.environ["BOBOT_MAX_SCOUT_VILLAGES"] = str(DEFAULT_MAX_SCOUT_VILLAGES)
    if dashboard_status is not None:
        dashboard_status(account_state["account_id"], {})

    def read_and_report_player_resources(frame):
        hud = read_player_resource_hud(frame)
        if dashboard_status is not None:
            dashboard_status(account_state["account_id"], {
                name: getattr(reading, "amount", None)
                for name, reading in hud.resources.items()
            })
        return hud

    donation_suspended = False

    def enter_attack(**kwargs):
        if donation_suspended:
            kwargs["troop_donation_enabled"] = False
        return run_attack_button_sequence(**kwargs)

    def save_account_resource_snapshot(hud, **_):
        return save_player_resource_snapshot(
            hud,
            profiles_root=state_store.profiles_root if state_store else (WORKER_DIR or PROJECT) / "profiles",
            account_id=account_state["account_id"] if account_state else "account_1",
        )

    home_village_callbacks = build_home_village_runtime_callbacks(
        project_dir=PROJECT,
        adb_path=ADB,
        device=DEVICE,
        screenshots_dir=SCREENSHOTS,
        adb=adb,
        capture_screenshot=capture_screenshot,
        capture_screenshot_frame=managed_capture_screenshot_frame,
        resource_workflow=run_resource_workflow,
        validate_live_resources=validate_live_resources,
        resource_detection_result=ResourceDetectionResult,
        build_one_per_resource_plan=build_one_per_resource_plan,
        collection_execution_result=CollectionExecutionResult,
        execute_one_per_resource=execute_one_per_resource,
        read_player_resource_hud=read_and_report_player_resources,
        save_player_resource_snapshot=save_account_resource_snapshot,
        attack_workflow=run_attack_workflow,
        run_attack_button_sequence=enter_attack,
        ranked_enabled=account_modules.get("ranked_attacks", True),
        troop_requests_enabled=account_modules.get("troop_requests", True),
        troop_donation_enabled=account_modules.get("troop_donation", False),
        timing_range_from_env=timing_range_from_env,
        human_pause=human_pause,
        run_pre_attack_gestures=run_pre_attack_gestures,
        zoom_out=send_centered_pinch_zoom_out,
        require_gameplay_allowed=require_gameplay_allowed,
        cancel_check=shutdown_event.is_set,
        operation_progress_callback=operation_progress_callback,
        save_scouting_diagnostic=save_scouting_diagnostic,
        battle_workflow=run_battle_workflow,
        verify_home_village=verify_home_village,
        require_home_village_verified=require_home_village_verified,
        on_home_village_unknown=lambda result: (
            request_runtime_home_village_recovery(
                result,
                workflow="battle",
                operation="post_return_home_village_verification",
                capture_frame_fn=lambda timeout: managed_capture_screenshot_frame(
                    "hv_verify", timeout_seconds=timeout
                ),
            )
        ),
        managed_resolve_post_return_screen=managed_resolve_post_return_screen,
        post_battle_rewards_workflow=handle_post_battle_rewards,
        managed_verify_home_village=managed_verify_home_village_for_star_bonus,
        verify_star_bonus_post_return_home=managed_verify_home_village_for_star_bonus,
        handle_late_reward=handle_late_reward,
        stop_immediately=pause_event is not None,
        star_bonus_manager=run_star_bonus_manager,
        observe_screen=observe_startup_screen,
        home_village_state=HOME_VILLAGE_VERIFICATION,
        logger=logging,
        sleep=time.sleep,
    )
    def resource_step():
        return home_village_callbacks.resource_step()

    def refresh_dashboard_village_status(checkpoint):
        if dashboard_status is None:
            return
        while True:
            try:
                handle_late_reward()
                status = check_village_status(
                    project_dir=PROJECT,
                    capture=lambda label: managed_capture_screenshot_frame(
                        f"{checkpoint}_{label}"
                    ),
                    tap=lambda x, y: adb(
                        "shell", "input", "tap", str(x), str(y)
                    ),
                    cancelled=shutdown_event.is_set,
                )
                dashboard_status(
                    account_state["account_id"], {}, village=status
                )
                logging.info(
                    "[VILLAGE STATUS] checkpoint=%s readings=%s",
                    checkpoint,
                    status,
                )
                return
            except ScreenRecoveryRequired as exc:
                recover_runtime_screen(exc)

    attack_step = home_village_callbacks.attack_step
    farming_battle_step = home_village_callbacks.farming_battle_step
    post_battle_rewards_step = home_village_callbacks.post_battle_rewards_step
    star_bonus_step = home_village_callbacks.star_bonus_step

    # Preserve the existing diagnostic-only mode.
    if os.environ.get("BOBOT_HUD_VERIFY_ONLY") == "1":
        if shutdown_event.is_set():
            return _complete_shutdown(
                shutdown_event, lifecycle, requested_stop_reason
            )
        try:
            resource_step()
        except WorkflowCancelled as exc:
            reason = (
                requested_stop_reason
                if shutdown_event.is_set()
                else str(exc)
            )
            if operation_progress_callback is not None:
                operation_progress_callback("shutdown_completed")
            return _complete_shutdown(
                shutdown_event, lifecycle, reason
            )

        if shutdown_event.is_set():
            return _complete_shutdown(
                shutdown_event, lifecycle, requested_stop_reason
            )
        logging.warning(
            "[HUD VERIFY ONLY] Collection and HUD stages finished. "
            "Stopping before Attack Flow and scouting."
        )
        return 0

    def recover_runtime_screen(exc):
        """Restart from a safe boundary and return to the same cycle."""
        nonlocal donation_suspended
        if shutdown_event.is_set():
            raise WorkflowCancelled("Console Ctrl+C during screen recovery")

        if isinstance(exc, ScoutingLimitReached):
            screen_monitor.request_recovery(
                workflow="home_village",
                operation="scouting_limit",
                reason=str(exc),
            )
        if isinstance(exc, DonationScreenRecoveryRequired):
            logging.warning("[RECOVERY] Relaunching after a stuck donation dialog: %s", exc)

            def verify_active():
                if switcher is not None and active_account in switcher.account_names:
                    if switcher.verify_account((active_account,)) != active_account:
                        raise AccountVerificationRequired("Could not verify the active account after donation recovery.")

            recover_game_and_verify(verify_active)
            donation_suspended = True
            logging.warning("[RECOVERY] Donations suspended for this account session. Resuming the saved attack slot.")
            if operation_progress_callback is not None:
                operation_progress_callback("recovery_completed")
            screen_monitor.acknowledge_recovery()
            home_village_callbacks.mark_startup_camera_prepared()
            observe_startup_screen(
                "recognized", workflow="runtime_recovery", operation="home_village_verified",
                observed_screen=HOME_VILLAGE_VERIFICATION,
            )
            return True

        if not screen_monitor.recovery_latched:
            screen_monitor.request_recovery(
                workflow="runtime", operation="workflow_verification", reason=str(exc),
            )

        logging.warning(
            "[RECOVERY] Recovering at a safe workflow boundary: %s",
            exc,
        )
        recovery_result = run_game_recovery(
            startup=lambda: run_startup_once(skip_force_stop=True),
            prepare=prepare_recovery_attempt,
            cancel_check=shutdown_event.is_set,
            logger=logging,
        )

        if recovery_result.cancelled:
            reason = (
                requested_stop_reason
                if shutdown_event.is_set()
                else recovery_result.reason or "Runtime recovery cancelled"
            )
            raise WorkflowCancelled(reason)

        if not recovery_result.success:
            if lifecycle.state in {
                LifecycleState.STARTING,
                LifecycleState.READY,
                LifecycleState.RUNNING,
            }:
                lifecycle.transition(
                    LifecycleState.FAILED,
                    reason="Runtime screen recovery failed",
                )
            raise RuntimeError(
                recovery_result.reason or "Runtime screen recovery failed"
            )

        if operation_progress_callback is not None:
            operation_progress_callback("recovery_completed")

        if shutdown_event.is_set():
            raise WorkflowCancelled("Console Ctrl+C after screen recovery")

        # Clear the monitor only after run_game_recovery has confirmed a
        # fresh startup and independent Home Village verification.
        screen_monitor.acknowledge_recovery()
        home_village_callbacks.mark_startup_camera_prepared()

        # The startup workflow's final MonitorResult was created before the
        # latch was cleared, so that immutable result still reports
        # recovery_required=True. Publish a new recognized result from the
        # Home Village verification that run_game_recovery just completed.
        observe_startup_screen(
            "recognized",
            workflow="runtime_recovery",
            operation="home_village_verified",
            observed_screen=HOME_VILLAGE_VERIFICATION,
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

    def save_builder_return_error_artifacts(builder_result):
        """Save the failed Builder Base return frame and a same-name report."""
        account_id = str(account_state.get("account_id") or "unknown")
        safe_account = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in account_id
        )
        worker_id = str(WORKER_NUMBER or "1")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = (
            SCREENSHOTS / "errors"
            / f"builder_base_return_worker_{worker_id}_{safe_account}_{timestamp}.png"
        )
        report_path = image_path.with_suffix(".txt")
        screenshot_note = "not saved"
        try:
            frame = capture_screenshot_frame(
                "builder_base_return_error", timeout_seconds=5,
            )
            save_screenshot_diagnostic(frame, image_path)
            screenshot_note = str(image_path)
            logging.error("[BB RETURN] Saved failed return screenshot to %s", image_path)
        except Exception as exc:
            screenshot_note = f"capture/save failed: {type(exc).__name__}: {exc}"
            logging.exception("[BB RETURN] Could not save failed return screenshot.")

        report = (
            f"Worker: {worker_id}\n"
            f"Account slot: {account_id}\n"
            "Failure stage: Builder Base return to Home Village\n"
            f"Verified attacks: {builder_result.attacks_completed}/"
            f"{builder_result.attack_target}\n"
            f"Attempts used: {builder_result.attacks_used}/"
            f"{builder_result.attack_target}\n"
            f"Status: {builder_result.status}\n"
            f"Reason: {builder_result.reason}\n"
            f"Screenshot: {screenshot_note}\n"
            f"Timestamp: {datetime.now().isoformat(timespec='seconds')}\n"
        )
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(report, encoding="utf-8")
            logging.error("[BB RETURN] Saved failure report to %s", report_path)
        except OSError:
            logging.exception("[BB RETURN] Could not save failed return report.")

    builder_base_visit_enabled = account_modules.get(
        "builder_base_visit", True
    )
    builder_base_attacks_enabled = account_modules.get(
        "builder_base_attacks", True
    )
    home_base_spam_enabled = account_modules.get(
        "home_base_spam_attacks", False
    )
    builder_base_spam_enabled = account_modules.get(
        "builder_base_spam_attacks", False
    )
    logging.info(
        "[SETTINGS] Home Base spam: %s",
        "ENABLED" if home_base_spam_enabled else "DISABLED",
    )
    logging.info(
        "[SETTINGS] Builder Base spam: %s",
        "ENABLED" if builder_base_spam_enabled else "DISABLED",
    )
    clan_capital_collection_enabled = account_modules.get(
        "clan_capital_collection", True
    )
    force_star_bonus_when_full = account_modules.get(
        "force_star_bonus_when_full", True
    )

    cycle_rest = (
        account_state.get("settings", {}).get("cycle_rest", {})
        if isinstance(account_state, dict)
        and isinstance(account_state.get("settings"), dict)
        else {}
    )
    rest_min_minutes = cycle_rest.get("min_minutes", 1)
    rest_max_minutes = cycle_rest.get("max_minutes", 2)
    attack_ranges = account_state.get("settings", {}).get("attack_ranges", {})

    def choose_attack_target(base):
        limits = attack_ranges.get(base, DEFAULT_ATTACK_RANGES[base])
        minimum, maximum = limits["min_attacks"], limits["max_attacks"]
        return minimum if minimum == maximum else random.randint(minimum, maximum)

    builder_callbacks = None
    if builder_base_visit_enabled:
        if account_state is None or state_store is None:
            raise RuntimeError(
                "Builder Base integration requires the loaded account state "
                "and state store."
            )
        builder_callbacks = build_builder_base_runtime_callbacks(
            project_dir=PROJECT,
            adb=adb,
            capture_screenshot_frame=managed_capture_screenshot_frame,
            cancel_check=shutdown_event.is_set,
            zoom_out=send_centered_pinch_zoom_out,
            phase1_zoom_out=send_builder_base_phase1_pinch_zoom_out,
            memu_return_boat_fallback=os.environ.get("BOBOT_EMULATOR_VENDOR") == "MEmu",
            sleep=time.sleep,
            logger=logging,
        )

    def builder_attack_step(attack_number, *, progress_callback):
        wait_if_paused()
        return builder_callbacks.attack_step(attack_number, progress_callback=progress_callback)

    def save_resource_check_diagnostic(
        frame, hud, completion, *, checkpoint, attempt, recovery_action,
    ):
        """Save the exact resource-check frame and an account-tagged report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        account_id = (
            application_state.get("last_active_account")
            if isinstance(application_state, dict)
            else None
        ) or (account_state.get("account_id") if isinstance(account_state, dict) else None)
        account_label = "".join(
            char for char in str(account_id or "unknown_account")
            if char.isalnum() or char in "_-"
        ) or "unknown_account"
        worker_label = f"worker_{WORKER_NUMBER or 'unknown'}"
        folder = SCREENSHOTS / "resource_check_failures"
        base = folder / f"{checkpoint}_{account_label}_{timestamp}"
        image_path = base.with_suffix(".png")
        text_path = base.with_suffix(".txt")
        reason = (
            "Home Village resource fullness could not be verified: "
            + completion.reason
        )

        screenshot_saved = False
        try:
            saved_path = screenshot_debug_saver.save(
                frame, image_path, reason=reason,
            )
            screenshot_saved = True
            image_path = Path(saved_path)
        except Exception:
            logging.exception(
                "[CYCLE RESOURCE CHECK] Could not save diagnostic screenshot."
            )

        lines = [
            "BoBot Home Village resource check failure",
            f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
            f"Worker: {worker_label}",
            f"Account: {account_label}",
            f"Checkpoint: {checkpoint}",
            f"Check attempt: {attempt}/2",
            f"Recovery action: {recovery_action}",
            f"Reason: {completion.reason}",
            f"All resources full: {completion.all_full}",
            f"Reliable decision: {completion.reliable}",
            "Resource readings:",
        ]
        for name, reading in getattr(hud, "resources", {}).items():
            bar = getattr(reading, "bar", None)
            lines.append(
                f"  {name}: status={getattr(bar, 'status', None)} "
                f"fill_ratio={getattr(bar, 'fill_ratio', None)} "
                f"confidence={getattr(bar, 'confidence', None)} "
                f"reason={getattr(bar, 'reason', '')}"
            )
        lines.extend((
            f"Screenshot saved: {screenshot_saved}",
            f"Screenshot path: {image_path}",
        ))
        try:
            folder.mkdir(parents=True, exist_ok=True)
            text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            logging.warning(
                "[CYCLE RESOURCE CHECK] Saved failure report: %s", text_path,
            )
        except Exception:
            logging.exception(
                "[CYCLE RESOURCE CHECK] Could not save diagnostic report."
            )
        return image_path, text_path

    def read_home_village_storage_state(checkpoint: str):
        """Read storage state; recover once if the fullness decision is unclear."""
        for attempt in range(1, 3):
            if shutdown_event.is_set():
                raise WorkflowCancelled(
                    "Cycle stopped before Home Village resource check."
                )
            frame = managed_capture_screenshot_frame(checkpoint)
            hud = read_and_report_player_resources(frame)
            completion = evaluate_storage_completion(hud)
            summary = {
                name: {
                    "status": getattr(reading.bar, "status", None),
                    "fill_ratio": getattr(reading.bar, "fill_ratio", None),
                    "confidence": getattr(reading.bar, "confidence", None),
                    "reason": getattr(reading.bar, "reason", ""),
                }
                for name, reading in getattr(hud, "resources", {}).items()
            }
            logging.info(
                "[CYCLE RESOURCE CHECK] checkpoint=%s attempt=%d/2 "
                "Home Village status=%s all_full=%s reliable=%s reason=%s",
                checkpoint,
                attempt,
                summary,
                completion.all_full,
                completion.reliable,
                completion.reason,
            )
            if completion.reliable:
                return completion

            recovery_action = (
                "Restart Clash of Clans and retry the resource check"
                if attempt == 1
                else "Recovery already attempted; stop safely"
            )
            save_resource_check_diagnostic(
                frame,
                hud,
                completion,
                checkpoint=checkpoint,
                attempt=attempt,
                recovery_action=recovery_action,
            )
            if attempt == 2:
                raise RuntimeError(
                    "Home Village resource fullness remains uncertain after "
                    "one recovery attempt: " + completion.reason
                )

            logging.warning(
                "[CYCLE RESOURCE CHECK] Readings are uncertain; restarting "
                "Clash of Clans and retrying once."
            )

            def startup_after_resource_recovery():
                startup_result = run_startup_once(skip_force_stop=True)
                if getattr(startup_result, "state", None) != HOME_VILLAGE_VERIFICATION:
                    raise RuntimeError(
                        "Clash of Clans reopened without a verified Home Village."
                    )
                expected_account = (
                    application_state.get("last_active_account")
                    if isinstance(application_state, dict)
                    else None
                ) or (account_state.get("account_id") if isinstance(account_state, dict) else None)
                if (
                    switcher is not None
                    and expected_account in switcher.account_names
                    and switcher.verify_account((expected_account,)) != expected_account
                ):
                    raise RuntimeError(
                        f"Active account could not be verified after resource-check "
                        f"recovery ({expected_account})."
                    )
                return startup_result

            recovery_result = run_game_recovery(
                startup=startup_after_resource_recovery,
                prepare=prepare_recovery_attempt,
                cancel_check=shutdown_event.is_set,
                max_attempts=1,
                delay_min_seconds=0,
                delay_max_seconds=0,
                logger=logging,
            )
            if recovery_result.cancelled:
                raise WorkflowCancelled(
                    recovery_result.reason or "Resource-check recovery cancelled."
                )
            if not recovery_result.success:
                raise RuntimeError(
                    recovery_result.reason or "Resource-check recovery failed."
                )
            home_village_callbacks.mark_startup_camera_prepared()
            logging.info(
                "[CYCLE RESOURCE CHECK] Recovery verified Home Village; "
                "re-reading resources before farming."
            )
        raise RuntimeError("Home Village resource check exited unexpectedly.")

    def interruptible_cycle_rest(duration_seconds: int) -> None:
        remaining = float(duration_seconds)
        while remaining > 0:
            if shutdown_event.is_set():
                raise WorkflowCancelled(
                    "Cycle rest interrupted by console shutdown."
                )
            interval = min(1.0, remaining)
            time.sleep(interval)
            remaining -= interval
        if shutdown_event.is_set():
            raise WorkflowCancelled(
                "Cycle rest interrupted by console shutdown."
            )

    cycle_number = 0
    home_village_status_start_checked = False
    while True:
        try:
            wait_if_paused()
        except WorkflowCancelled:
            return _complete_shutdown(
                shutdown_event, lifecycle, requested_stop_reason
            )
        if shutdown_event.is_set():
            return _complete_shutdown(shutdown_event, lifecycle, requested_stop_reason)

        cycle_progress = account_state.setdefault(
            "cycle_progress",
            {
                "status": "idle",
                "stage": "idle",
                "home_attacks_used": 0,
                "home_attack_target": DEFAULT_CYCLE_ATTACKS,
                "home_attack_in_progress": False,
            },
        )
        resuming_cycle = cycle_progress.get("status") in {
            "running", "interrupted"
        }
        if not resuming_cycle:
            cycle_progress.update(
                {
                    "status": "running",
                    "stage": "home_village",
                    "home_attacks_used": 0,
                    "home_attack_target": (
                        MAX_CYCLE_ATTACKS
                        if home_base_spam_enabled
                        else choose_attack_target("home_village")
                    ),
                    "home_attack_in_progress": False,
                }
            )
            builder_state = account_state.get("builder_base")
            if isinstance(builder_state, dict) and builder_state.get("status") not in {
                "running", "interrupted", "indeterminate",
            }:
                builder_state.update(
                    status="idle",
                    attack_target=(
                        MAX_CYCLE_ATTACKS
                        if builder_base_spam_enabled
                        else choose_attack_target("builder_base")
                    ),
                    attacks_completed=0,
                    attacks_used=0,
                    current_attack=0,
                    last_known_stage=None,
                    indeterminate=False,
                    started_at=None,
                    ended_at=None,
                )
            if state_store is not None:
                state_store.save_account_state(account_state)
        else:
            logging.warning(
                "[CYCLE RESUME] Continuing saved cycle at stage=%s, "
                "Home attacks used=%d/%d.",
                cycle_progress.get("stage"),
                cycle_progress.get("home_attacks_used", 0),
                cycle_progress["home_attack_target"],
            )

        home_attack_target = cycle_progress["home_attack_target"]
        cycle_number += 1
        logging.info(
            "[OVERALL CYCLE] Starting cycle %d. Home target=%d, Builder Base target=%s.",
            cycle_number,
            home_attack_target,
            account_state.get("builder_base", {}).get("attack_target")
            if builder_base_visit_enabled else "visit disabled",
        )

        if (
            cycle_progress.get("stage") != "builder_base"
            and dashboard_status is not None
            and not home_village_status_start_checked
        ):
            try:
                refresh_dashboard_village_status("pre_farming")
                if shutdown_event.is_set():
                    raise WorkflowCancelled(
                        "Stopped after pre-farming village status check."
                    )
                # The status panels can shift the map. Force the next resource
                # collection to run its two-gesture Home Village zoom-out.
                home_village_callbacks.mark_startup_camera_unprepared()
            except WorkflowCancelled:
                if operation_progress_callback is not None:
                    operation_progress_callback("shutdown_completed")
                return _complete_shutdown(
                    shutdown_event, lifecycle, requested_stop_reason
                )
            home_village_status_start_checked = True

        if cycle_progress.get("stage") == "builder_base":
            home_storage = None
            home_attacks_used = cycle_progress.get("home_attacks_used", 0)
            farming_result = FarmingCycleResult(
                completed=True,
                safety_stopped=False,
                stop_reason="Resuming after the Home Village phase completed.",
                attacks_completed=home_attacks_used,
                batches_completed=0,
                batch_target=home_attack_target,
                storage_full=False,
            )
        else:
            try:
                home_storage = read_home_village_storage_state(
                    "cycle_resource_precheck"
                )
            except WorkflowCancelled:
                if operation_progress_callback is not None:
                    operation_progress_callback("shutdown_completed")
                return _complete_shutdown(
                    shutdown_event, lifecycle, requested_stop_reason
                )
            except Exception:
                logging.exception(
                    "[CYCLE RESOURCE CHECK] Home Village precheck failed; "
                    "stopping safely before attacks."
                )
                return 1

        if cycle_progress.get("stage") == "builder_base":
            pass
        elif (
            home_storage.all_full
            and cycle_progress.get("home_attacks_used", 0) == 0
            and not force_star_bonus_when_full
        ):
            farming_result = FarmingCycleResult(
                completed=True,
                safety_stopped=False,
                stop_reason=(
                    "Home Village storages confirmed full; skipping this "
                    "cycle's Home Village attacks."
                ),
                attacks_completed=0,
                batches_completed=0,
                batch_target=home_attack_target,
                storage_full=True,
            )
            logging.info(
                "[FARMING] Home Village resources are full; skipping "
                "Star Bonus and Home Village attacks this cycle."
            )
        else:
            try:
                farming_result = run_farming_cycle(
                    resource_step=resource_step,
                    attack_step=attack_step,
                    battle_step=farming_battle_step,
                    star_bonus_step=star_bonus_step,
                    post_battle_rewards_step=post_battle_rewards_step,
                    sleep=time.sleep,
                    randint=random.randint,
                    logger=logging,
                    cancel_check=shutdown_event.is_set,
                    progress_callback=operation_progress_callback,
                    home_attack_target=home_attack_target,
                    initial_attacks_completed=cycle_progress.get(
                        "home_attacks_used", 0
                    ),
                    # Spam mode ends as soon as a reliable full-storage
                    # reading appears, even if that interrupts a batch.
                    resume_incomplete=(
                        resuming_cycle
                        and not home_base_spam_enabled
                        and not (
                            force_star_bonus_when_full
                            and home_storage is not None
                            and home_storage.all_full
                        )
                    ),
                    screen_recovery_step=recover_runtime_screen,
                )
            except ScreenRecoveryRequired as exc:
                raise RuntimeError(
                    "Screen recovery escaped the farming-cycle recovery boundary."
                ) from exc
            except WorkflowCancelled as exc:
                if (
                    exc.executed_taps is not None
                    and operation_progress_callback is not None
                ):
                    operation_progress_callback(
                        "deployment_cancelled",
                        exc.executed_taps,
                        indeterminate=exc.indeterminate,
                    )
                if operation_progress_callback is not None:
                    operation_progress_callback("shutdown_completed")
                reason = (
                    requested_stop_reason
                    if shutdown_event.is_set()
                    else str(exc)
                )
                return _complete_shutdown(
                    shutdown_event, lifecycle, reason
                )

        logging.info(
            "[FARMING RESULT] completed=%s safety_stopped=%s "
            "attacks=%d batches=%d storage_full=%s reason=%s",
            farming_result.completed,
            farming_result.safety_stopped,
            farming_result.attacks_completed,
            farming_result.batches_completed,
            farming_result.storage_full,
            farming_result.stop_reason,
        )

        if not should_run_builder_base(farming_result):
            logging.error(
                "[OVERALL CYCLE] Home Village cycle did not finish safely; "
                "skipping Builder Base and stopping."
            )
            return 1

        if (
            home_base_spam_enabled
            and cycle_progress.get("stage") == "home_village"
            and not farming_result.storage_full
        ):
            # Run another bounded, checkpointed batch on this same base.
            # The resource check after each attack decides when to advance.
            cycle_progress.update(
                {
                    "status": "running",
                    "stage": "home_village",
                    "home_attacks_used": 0,
                    "home_attack_target": MAX_CYCLE_ATTACKS,
                    "home_attack_in_progress": False,
                }
            )
            if state_store is not None:
                state_store.save_account_state(account_state)
            logging.info(
                "[HOME BASE SPAM] Resources are not all full; starting "
                "another checkpointed batch on %s.",
                account_state.get("account_id"),
            )
            continue

        if (
            cycle_progress.get("stage") == "home_village"
            and dashboard_status is not None
        ):
            try:
                refresh_dashboard_village_status("post_farming")
            except WorkflowCancelled:
                if operation_progress_callback is not None:
                    operation_progress_callback("shutdown_completed")
                return _complete_shutdown(
                    shutdown_event, lifecycle, requested_stop_reason
                )
            home_village_status_start_checked = False

        if cycle_progress.get("stage") == "home_village":
            cycle_progress["stage"] = "builder_base"
            cycle_progress["home_attack_in_progress"] = False
            if state_store is not None:
                state_store.save_account_state(account_state)

        builder_return_recovered = False
        if builder_base_visit_enabled:
            if shutdown_event.is_set():
                return _complete_shutdown(
                    shutdown_event, lifecycle, requested_stop_reason
                )
            try:
                require_gameplay_allowed("Builder Base visit")
            except WorkflowCancelled:
                if operation_progress_callback is not None:
                    operation_progress_callback("shutdown_completed")
                return _complete_shutdown(shutdown_event, lifecycle, requested_stop_reason)
            cycle_progress["stage"] = "builder_base"
            if state_store is not None:
                state_store.save_account_state(account_state)
            while True:
                try:
                    builder_result = run_builder_base_workflow(
                        account_state=account_state,
                        save_account_state=state_store.save_account_state,
                        navigate_to_builder_base=(
                            builder_callbacks.navigate_to_builder_base
                        ),
                        attack_step=builder_attack_step,
                        return_home_step=builder_callbacks.return_home_step,
                        resource_gate_step=builder_callbacks.resource_gate_step,
                        cancel_check=shutdown_event.is_set,
                        logger=logging,
                        attacks_enabled=builder_base_attacks_enabled,
                    )
                except ScreenRecoveryRequired as exc:
                    recover_runtime_screen(exc)
                    continue
                except WorkflowCancelled:
                    if operation_progress_callback is not None:
                        operation_progress_callback("shutdown_completed")
                    return _complete_shutdown(
                        shutdown_event,
                        lifecycle,
                        requested_stop_reason,
                    )

                # Some Builder Base helpers convert a failed screen capture
                # into an indeterminate result. Honor a confirmed connection
                # loss latch before interpreting that result or issuing more
                # gameplay actions.
                if screen_monitor.recovery_latched:
                    recover_runtime_screen(
                        ScreenRecoveryRequired(
                            "Connection Lost dialog was detected during "
                            "the Builder Base workflow."
                        )
                    )
                    continue
                break

            logging.info(
                "[BUILDER BASE RESULT] completed=%s safety_stopped=%s "
                "verified=%d used=%d/%d status=%s reason=%s",
                builder_result.completed,
                builder_result.safety_stopped,
                builder_result.attacks_completed,
                getattr(
                    builder_result,
                    "attacks_used",
                    builder_result.attacks_completed,
                ),
                builder_result.attack_target,
                builder_result.status,
                builder_result.reason,
            )
            if shutdown_event.is_set():
                if operation_progress_callback is not None:
                    operation_progress_callback("shutdown_completed")
                return _complete_shutdown(shutdown_event, lifecycle, requested_stop_reason)
            if (
                builder_result.status == "interrupted"
                and builder_result.attacks_used >= builder_result.attack_target
                and builder_result.reason
                == "Builder Base visit finished, but Home Village was not verified."
            ):
                save_builder_return_error_artifacts(builder_result)
                logging.warning(
                    "[BB RETURN] All configured Builder Base attack slots were consumed "
                    "(%d/%d; %d results verified). Relaunching CoC to restore Home Village, "
                    "then continuing this cycle without replaying used attacks.",
                    builder_result.attacks_used,
                    builder_result.attack_target,
                    builder_result.attacks_completed,
                )
                recover_runtime_screen(
                    ScreenRecoveryRequired(
                        "Builder Base boat/return verification failed after all "
                        "configured attacks were verified."
                    )
                )
                builder_state = account_state["builder_base"]
                builder_state.update(
                    {
                        "status": "completed",
                        "last_known_stage": "return_home_recovered",
                        "indeterminate": False,
                        "ended_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                if state_store is not None:
                    state_store.save_account_state(account_state)
                builder_return_recovered = True
                logging.warning(
                    "[BB RETURN] Home Village verified after relaunch. "
                    "Continuing with post-cycle checks; completed attacks will not repeat."
                )
            if (
                builder_base_spam_enabled
                and builder_base_attacks_enabled
                and builder_result.completed
                and not builder_result.safety_stopped
                and not builder_result.resources_full
            ):
                # The finite batch has ended safely. Reset only the Builder
                # Base visit progress and repeat it without re-running the
                # configured Home Base cycle.
                builder_state = account_state["builder_base"]
                builder_state.update(
                    {
                        "attack_target": MAX_CYCLE_ATTACKS,
                        "attacks_completed": 0,
                        "attacks_used": 0,
                        "current_attack": 0,
                        "status": "idle",
                        "last_known_stage": None,
                        "indeterminate": False,
                        "started_at": None,
                        "ended_at": None,
                    }
                )
                cycle_progress["status"] = "running"
                cycle_progress["stage"] = "builder_base"
                cycle_progress["home_attack_in_progress"] = False
                if state_store is not None:
                    state_store.save_account_state(account_state)
                logging.info(
                    "[BUILDER BASE SPAM] Storages are not both full; "
                    "starting another checkpointed batch on %s.",
                    account_state.get("account_id"),
                )
                continue
            if (
                (not builder_result.completed or builder_result.safety_stopped)
                and not builder_return_recovered
            ):
                return 1
        else:
            logging.info(
                "[BUILDER BASE] Visit module is disabled for account %s; "
                "skipping this cycle.",
                account_state.get("account_id")
                if isinstance(account_state, dict) else None,
            )

        try:
            # Refresh Home Village status after the optional Builder Base
            # visit/return and before the cycle rest.
            read_home_village_storage_state("cycle_resource_post_return")
        except WorkflowCancelled:
            if operation_progress_callback is not None:
                operation_progress_callback("shutdown_completed")
            return _complete_shutdown(
                shutdown_event, lifecycle, requested_stop_reason
            )
        except Exception:
            logging.exception(
                "[CYCLE RESOURCE CHECK] Post-cycle Home Village check "
                "failed; stopping safely before resting."
            )
            return 1

        # Clan Capital claims are a separate post-cycle step: they run whether
        # Builder Base was visited or skipped, and before account rotation/rest.
        if clan_capital_collection_enabled:
            for capital_attempt in range(1, 3):
                try:
                    capital_result = collect_clan_capital_gold(
                        project_dir=PROJECT,
                        capture_frame_fn=managed_capture_screenshot_frame,
                        tap=lambda x, y: adb(
                            "shell", "input", "tap", str(x), str(y)
                        ),
                        swipe_up=lambda: adb(
                            "shell", "input", "swipe",
                            "800", "650", "800", "350", "500", timeout=5,
                        ),
                        zoom_out=send_centered_pinch_zoom_out,
                        cancel_check=shutdown_event.is_set,
                        sleep=time.sleep,
                        logger=logging,
                    )
                    logging.info(
                        "[CLAN CAPITAL RESULT] status=%s found=%d confirmed=%d "
                        "unconfirmed=%d reason=%s",
                        capital_result.status,
                        capital_result.collect_buttons_found,
                        capital_result.collect_taps_confirmed,
                        capital_result.collect_taps_unconfirmed,
                        capital_result.reason,
                    )
                    break
                except WorkflowCancelled:
                    if operation_progress_callback is not None:
                        operation_progress_callback("shutdown_completed")
                    return _complete_shutdown(
                        shutdown_event, lifecycle, requested_stop_reason
                    )
                except ScreenRecoveryRequired as exc:
                    if capital_attempt == 1:
                        logging.warning(
                            "[CLAN CAPITAL] Recovering before retry: %s", exc
                        )
                        recover_runtime_screen(exc)
                        continue
                    logging.exception(
                        "[CLAN CAPITAL] Could not complete safely after recovery; "
                        "stopping before account switch or rest."
                    )
                    return 1
                except Exception:
                    logging.exception(
                        "[CLAN CAPITAL] Unexpected collection failure; stopping "
                        "before account switch or rest."
                    )
                    return 1
        else:
            logging.info(
                "[CLAN CAPITAL] Collection disabled for account %s; skipping.",
                account_state.get("account_id"),
            )

        if (
            farming_result.completed
            and not farming_result.safety_stopped
            and operation_progress_callback is not None
        ):
            operation_progress_callback("operation_completed")

        # If Builder Base is disabled, operation_completed still closes the
        # cycle. Ensure cycle state is durable before resting/relaunching.
        if cycle_progress.get("stage") != "complete":
            cycle_progress["status"] = "completed"
            cycle_progress["stage"] = "complete"
            cycle_progress["home_attack_in_progress"] = False
            if state_store is not None:
                state_store.save_account_state(account_state)

        if shutdown_event.is_set():
            return _complete_shutdown(
                shutdown_event, lifecycle, requested_stop_reason
            )

        if switching_enabled and not shutdown_event.is_set():
            target = next_account(active_account, switch_accounts)
            if target is not None:
                logging.info(
                    "[OVERALL CYCLE] Cycle %d finished. Switching to %s.",
                    cycle_number, target,
                )
                try:
                    wait_if_paused()
                    switch_with_recovery(target, identities)
                except WorkflowCancelled:
                    if shutdown_event.is_set():
                        return _complete_shutdown(shutdown_event, lifecycle, requested_stop_reason)
                    raise
                commit_switch(target)
                return _ACCOUNT_SWITCHED

        rest_minutes = random.randint(rest_min_minutes, rest_max_minutes)
        rest_seconds = rest_minutes * 60
        logging.info(
            "[OVERALL CYCLE] Cycle %d finished. Force-stopping Clash of "
            "Clans, then resting for %d minute(s) before the next check.",
            cycle_number,
            rest_minutes,
        )
        try:
            wait_if_paused()
            stop_game_process(
                package=PACKAGE,
                adb=adb,
                WaitPolicy=WaitPolicy,
                wait_until=wait_until,
                logger=logging,
                cancel_check=shutdown_event.is_set,
            )
            interruptible_cycle_rest(rest_seconds)
            wait_if_paused()
            startup_result = run_startup_once(skip_force_stop=True)
        except WorkflowCancelled as exc:
            if operation_progress_callback is not None:
                operation_progress_callback("shutdown_completed")
            reason = (
                requested_stop_reason
                if shutdown_event.is_set()
                else str(exc)
            )
            return _complete_shutdown(
                shutdown_event, lifecycle, reason
            )
        except Exception:
            logging.exception(
                "[OVERALL CYCLE] Restart after rest failed; "
                "stopping safely."
            )
            return 1

        if getattr(startup_result, "state", None) != HOME_VILLAGE_VERIFICATION:
            logging.error(
                "[OVERALL CYCLE] Restart did not verify Home Village; "
                "stopping before another cycle. state=%s",
                getattr(startup_result, "state", None),
            )
            return 1
        home_village_callbacks.mark_startup_camera_prepared()
        logging.info(
            "[OVERALL CYCLE] Restart complete; Home Village verified. "
            "Rechecking enabled base resources."
        )


def main(*, shutdown_event=None, lifecycle=None, state_store=None, pause_event=None, startup_account=None,
         dashboard_status=None):
    """Run BoBot with persistent application and account session state."""
    initialize_runtime()
    shutdown_event = shutdown_event if shutdown_event is not None else Event()
    lifecycle = lifecycle if lifecycle is not None else LifecycleManager()

    # Preserve the existing safety gate: do not access persisted state or
    # device workflows when device interaction is disabled.
    if os.environ.get("BOBOT_ENABLE_DEVICE_INTERACTION") != "1":
        return _run_application(
            shutdown_event=shutdown_event,
            lifecycle=lifecycle,
        )

    store = state_store if state_store is not None else StateStore(
        (WORKER_DIR or PROJECT) / "profiles"
    )
    if startup_account is not None and startup_account not in ACCOUNT_IDS:
        raise ValueError("Dashboard startup account must be a slot from 1 through 6.")
    keep_loaded_game = False
    while True:
        result = _run_account_session(
            store, shutdown_event, lifecycle, keep_loaded_game, pause_event, startup_account,
            dashboard_status,
        )
        if result is not _ACCOUNT_SWITCHED:
            return result
        if shutdown_event.is_set():
            return 0
        startup_account = None
        lifecycle = LifecycleManager()
        keep_loaded_game = True


def _run_account_session(
    store, shutdown_event, lifecycle, keep_loaded_game, pause_event, startup_account, dashboard_status,
):
    # Loading and validation happen before any device interaction.
    application_state = store.load_application_state()
    account_switch_settings(application_state)
    account_id = application_state["last_active_account"]
    account_state = store.load_account_state(account_id) if startup_account is None else None

    session_started_at = datetime.now().isoformat(timespec="seconds")

    application_state["last_session"] = {
        "lifecycle_state": "STARTING",
        "shutdown_reason": None,
        "started_at": session_started_at,
        "ended_at": None,
    }
    application_state["updated_at"] = session_started_at

    # Record the new session boundary before issuing any device command.
    if account_state is not None:
        store.save_account_state(account_state)
    store.save_application_state(application_state)

    try:
        persist_operation_progress = build_operation_progress_callback(
            account_state=account_state,
            save_account_state=store.save_account_state,
            logger=logging,
        ) if account_state is not None else None

        result = _run_application(
            shutdown_event=shutdown_event,
            lifecycle=lifecycle,
            operation_progress_callback=persist_operation_progress,
            account_state=account_state,
            state_store=store,
            application_state=application_state,
            keep_loaded_game=keep_loaded_game,
            pause_event=pause_event,
            startup_account=startup_account,
            dashboard_status=dashboard_status,
        )

    except Exception:
        if not lifecycle.is_terminal:
            lifecycle.transition(
                LifecycleState.FAILED,
                reason="Unexpected application failure",
            )

        ended_at = datetime.now().isoformat(timespec="seconds")
        application_state["last_session"]["lifecycle_state"] = (
            lifecycle.state.name
        )
        application_state["last_session"]["shutdown_reason"] = (
            "unexpected_failure"
        )
        application_state["last_session"]["ended_at"] = ended_at
        application_state["updated_at"] = ended_at

        try:
            store.save_application_state(application_state)
            if account_state is not None:
                store.save_account_state(account_state)
        except Exception:
            logging.exception(
                "[PERSISTENCE] Unable to save failure state. "
                "Preserving the original application exception."
            )

        raise

    # Complete lifecycle transitions for normal returns, including
    # diagnostic-only runs that otherwise return while still RUNNING.
    if not lifecycle.is_terminal:
        if not lifecycle.shutdown_requested:
            lifecycle.request_shutdown(
                reason="Application workflow completed"
            )

        if lifecycle.state is LifecycleState.STOP_REQUESTED:
            lifecycle.transition(
                LifecycleState.STOPPING,
                reason="Application workflow reached its return boundary",
            )
            lifecycle.transition(
                LifecycleState.STOPPED,
                reason="Application workflow completed",
            )

    ended_at = datetime.now().isoformat(timespec="seconds")

    application_state["last_session"]["lifecycle_state"] = (
        lifecycle.state.name
    )
    application_state["last_session"]["shutdown_reason"] = (
        lifecycle.shutdown_reason or "Application workflow completed"
    )
    application_state["last_session"]["ended_at"] = ended_at
    application_state["updated_at"] = ended_at

    if account_state is not None:
        store.save_account_state(account_state)
    store.save_application_state(application_state)

    logging.info(
        "[PERSISTENCE] Session state saved. lifecycle=%s account=%s",
        lifecycle.state.name,
        application_state["last_active_account"],
    )

    return result

def run_console():
    """Run BoBot with Ctrl+C connected to the shared shutdown event."""
    shutdown_event = Event()
    previous_handler = signal.getsignal(signal.SIGINT)

    def request_shutdown(signum, frame):
        # Signal handlers must remain minimal: no locks or logging here.
        shutdown_event.set()

    signal.signal(signal.SIGINT, request_shutdown)
    try:
        return main(shutdown_event=shutdown_event)
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    try:
        if os.environ.get("BOBOT_ENABLE_DEVICE_INTERACTION") == "1":
            migrate_worker_one(PROJECT)
            with worker_session(PROJECT, int(WORKER_NUMBER), DEVICE):
                raise SystemExit(run_console())
        raise SystemExit(run_console())
    except Exception:
        logging.exception("BoBot Build %s failed", BUILD_ID)
        raise
