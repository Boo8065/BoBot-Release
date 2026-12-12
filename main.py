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

from core.state.account_rotation import (
    ACCOUNT_IDS,
    account_switch_settings,
    next_account,
    reconcile_account_profiles,
    recover_interrupted_profile_replacement,
)
from core.device.device_io import run_adb_command
from core.device.device_safety import (
    require_device_interaction_enabled as require_device_interaction_enabled,
)
from core.recovery.game_recovery import run_game_recovery
from core.gestures.home_village_zoom import (
    send_builder_base_phase1_pinch_zoom_out as _send_builder_base_phase1_pinch_zoom_out,
    send_centered_pinch_zoom_in as _send_centered_pinch_zoom_in,
    send_centered_pinch_zoom_out as _send_centered_pinch_zoom_out,
)
from core.runtime.human_timing import human_pause, timing_range_from_env
from core.runtime.lifecycle import (
    LifecycleManager,
    LifecycleState,
    ScreenRecoveryRequired,
    WorkflowCancelled,
)
from core.gestures.pre_attack_gesture import run_pre_attack_gestures
from core.runtime.runtime_environment import (
    create_runtime_environment,
    initialize_runtime_environment,
)
from core.state.session_checkpoints import build_operation_progress_callback
from core.state.state_models import (
    DEFAULT_MAX_SCOUT_VILLAGES,
    worker_event_settings,
)
from core.screen_state.coordinator import PostReturnScreenCoordinator, STAR_BONUS_REWARD_STATES
from core.screen_state.connection_lost import detect_connection_lost
from core.runtime.screen_monitor import ScreenMonitor
from core.screen_state.popup_handler import dismiss_home_village_popup
from core.screenshot import ScreenshotDebugSaver, ScreenshotManager
from core.screenshot.screenshot_capture import (
    capture_screenshot_frame as capture_frame_from_adb,
)
from core.screenshot.screenshot_capture import (
    save_screenshot_diagnostic,
)
from core.state.state_store import StateStore
from core.state.worker_storage import migrate_worker_one, worker_root, worker_session
from core.screenshot.memu_switch_capture import capture_memu_switch_frame
from core.runtime.timing import WaitPolicy, wait_until
from version import BUILD_ID
from vision.home_village.attack_flow_detection import (
    detect_button_template,
    run_attack_button_sequence,
)
from vision.home_village.home_village_verification import verify_home_village
from vision.resources.live_resource_validation import validate_live_resources
from vision.resources.player_resource_hud import read_player_resource_hud
from vision.resources.resource_collection_execution import (
    CollectionExecutionResult,
    build_one_per_resource_plan,
    execute_one_per_resource,
)
from vision.resources.resource_detection import ResourceDetectionResult
from vision.resources.resource_profile_store import save_player_resource_snapshot
from vision.home_village.star_bonus_detection import detect_star_bonus_screen
from workflows.account.account_session import (
    AccountSwitchSession,
    run_account_switch_startup,
)
from workflows.account.account_switching import (
    AccountSwitcher,
    AccountVerificationRequired as AccountVerificationRequired,
)
from workflows.home_village.attack_workflow import run_attack_workflow
from workflows.builder_base.builder_base_callbacks import (
    build_builder_base_runtime_callbacks,
)
from workflows.builder_base.builder_base_navigation import detect_home_village_combined, navigate_to_home_village
from workflows.builder_base.builder_base_workflow import run_builder_base_workflow
from workflows.home_village.battle_workflow import run_battle_workflow
from workflows.session.cycle_reports import (
    save_builder_return_report,
    save_resource_check_report,
)
from workflows.session.farming_cycle import (
    HOME_VILLAGE_VERIFICATION,
    run_farming_cycle,
)
from workflows.home_village.home_village_callbacks import (
    build_home_village_runtime_callbacks,
)
from workflows.home_village.home_village_status import check_village_status
from workflows.home_village.clan_capital_collection import collect_clan_capital_gold
from workflows.events.crafting import run_crafting_check
from workflows.events.pick_a_reward import build_popup_handler
from workflows.session.runtime_screen_recovery import RuntimeScreenRecovery
from workflows.home_village.post_battle_rewards import handle_post_battle_rewards
from workflows.home_village.resources import run_resource_workflow
from workflows.session.session_cycle import (
    CycleActions,
    CycleEnd,
    CycleSettings,
    SessionCycle,
)
from workflows.session.session_recovery import SessionRecovery, verify_active_account
from workflows.star_bonus.manager import run_star_bonus_manager
from workflows.session.startup import (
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

    # Callables that are defined later or replaced in tests are looked up when
    # recovery runs, not when this object is built.
    session_recovery = SessionRecovery(
        run_startup_once=run_startup_once,
        prepare_recovery_attempt=prepare_recovery_attempt,
        run_game_recovery=lambda **kwargs: run_game_recovery(**kwargs),
        verify_active_account=lambda: verify_recovered_active_account(),
        home_village_state=HOME_VILLAGE_VERIFICATION,
        shutdown_event=shutdown_event,
        lifecycle=lifecycle,
        screen_monitor=screen_monitor,
        observe_screen=observe_startup_screen,
        mark_camera_prepared=lambda: (
            home_village_callbacks.mark_startup_camera_prepared()
        ),
        wait_if_paused=wait_if_paused,
        capture_frame=lambda label: capture_screenshot_frame(label),
        save_frame=lambda frame, path: save_screenshot_diagnostic(frame, path),
        screenshots_dir=SCREENSHOTS,
        requested_stop_reason=requested_stop_reason,
        pause_event=pause_event,
        keep_loaded_game=keep_loaded_game,
        operation_progress_callback=operation_progress_callback,
    )
    recover_runtime_screen = session_recovery.recover_runtime_screen

    try:
        startup_result = session_recovery.start()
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
    active_account = (
        application_state.get("last_active_account")
        if isinstance(application_state, dict)
        else None
    )
    if application_state is not None:
        if startup_account is not None or switching_enabled or pending_switch is not None or (
            pause_event is not None and keep_loaded_game
        ):
            active_account = application_state["last_active_account"]

            def verify_switch_home(timeout_seconds=None):
                verification_deadline = (
                    time.monotonic() + timeout_seconds
                    if timeout_seconds is not None
                    else None
                )
                popup_tapped = False

                def tap_switch_popup(x, y):
                    nonlocal popup_tapped
                    popup_tapped = True
                    adb("shell", "input", "tap", str(x), str(y))

                def capture_switch_home(timeout):
                    if shutdown_event.is_set():
                        raise WorkflowCancelled("Account switch verification cancelled.")
                    step_deadline = time.monotonic() + timeout
                    if verification_deadline is not None:
                        step_deadline = min(step_deadline, verification_deadline)
                    remaining = step_deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(["adb", "screencap"], timeout)
                    frame = managed_capture_screenshot_frame(
                        "account_switch_home", timeout_seconds=remaining,
                    )
                    if popup_tapped or step_deadline - time.monotonic() <= 0.75:
                        return frame
                    if classify_startup_reward_screen(frame).state in STAR_BONUS_REWARD_STATES:
                        return frame

                    def capture_popup_check(label):
                        remaining = step_deadline - time.monotonic()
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
                    remaining = (
                        verification_deadline - time.monotonic()
                        if verification_deadline is not None
                        else None
                    )
                    if remaining is not None and remaining <= 0:
                        raise subprocess.TimeoutExpired(["adb", "screencap"], timeout_seconds)
                    verification = verify_home_village(
                        str(ADB), DEVICE, SCREENSHOTS, on_log=logging.info,
                        **({"timeout_seconds": min(10.0, remaining)} if remaining is not None else {}),
                        capture_frame_fn=capture_switch_home,
                    )
                    if verification.state == HOME_VILLAGE_VERIFICATION:
                        return
                    if verification_deadline is not None and time.monotonic() >= verification_deadline:
                        raise subprocess.TimeoutExpired(["adb", "screencap"], timeout_seconds)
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

            account_session = AccountSwitchSession(
                switcher=switcher,
                state_store=state_store,
                application_state=application_state,
                recover_game_and_verify=session_recovery.recover_game_and_verify,
                reconcile_profiles=reconcile_account_profiles,
                dashboard_status=dashboard_status,
                worker_number=WORKER_NUMBER,
            )
            try:
                switch_startup = run_account_switch_startup(
                    account_session,
                    state_store=state_store,
                    account_state=account_state,
                    active_account=active_account,
                    startup_account=startup_account,
                    switching_enabled=switching_enabled,
                    switch_accounts=switch_accounts,
                    pending_switch=pending_switch,
                    keep_loaded_game=keep_loaded_game,
                    wait_if_paused=wait_if_paused,
                )
                if switch_startup.switched:
                    return _ACCOUNT_SWITCHED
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

    def enter_attack(**kwargs):
        if session_recovery.donation_suspended:
            kwargs["troop_donation_enabled"] = False
        return run_attack_button_sequence(**kwargs)

    def save_account_resource_snapshot(hud, **_):
        return save_player_resource_snapshot(
            hud,
            profiles_root=state_store.profiles_root if state_store else (WORKER_DIR or PROJECT) / "profiles",
            account_id=account_state["account_id"] if account_state else "account_1",
        )

    event_settings = worker_event_settings(application_state)
    logging.info(
        "[EVENTS] Pick a Reward: %s",
        "ENABLED" if event_settings["pick_a_reward"] else "DISABLED",
    )
    logging.info(
        "[EVENTS] Crafting Event: %s",
        "ENABLED" if event_settings["crafting_event"] else "DISABLED",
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
        handle_battle_popup=build_popup_handler(
            enabled=event_settings["pick_a_reward"],
            capture=lambda: screenshot_manager.capture("pick_a_reward"),
            tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y), timeout=5),
            project_dir=PROJECT,
            screenshots_dir=SCREENSHOTS,
            logger=logging,
            # Console Stop waits for the battle to end, so keep clearing popups.
            cancel_check=shutdown_event.is_set if pause_event is not None else None,
        ),
        stop_immediately=pause_event is not None,
        star_bonus_manager=run_star_bonus_manager,
        observe_screen=observe_startup_screen,
        home_village_state=HOME_VILLAGE_VERIFICATION,
        logger=logging,
        sleep=time.sleep,
    )
    def resource_step():
        return home_village_callbacks.resource_step()

    status_screens_saved = set()

    def save_status_screen(frame, tab):
        # One screen per tab in each account session keeps the folder small.
        if tab in status_screens_saved:
            return
        status_screens_saved.add(tab)
        screenshot_debug_saver.save(
            frame,
            SCREENSHOTS / "debug" / (
                f"village_status_{tab}_{datetime.now():%Y%m%d_%H%M%S}.png"
            ),
            reason=f"Village status: {tab} not clear",
        )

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
                    save_problem_screen=save_status_screen,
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

    def verify_recovered_active_account():
        verify_active_account(
            active_account=active_account,
            state_store=state_store,
            switcher=switcher,
            build_switcher=lambda: AccountSwitcher(
                project_dir=PROJECT,
                profiles_root=state_store.profiles_root,
                screenshots_dir=SCREENSHOTS,
                capture=managed_capture_screenshot_frame,
                tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y)),
                swipe_up=lambda: adb("shell", "input", "swipe", "1200", "780", "1200", "410", "500"),
                verify_home=lambda: None,
                cancel_check=shutdown_event.is_set,
            ),
        )

    cycle_settings = CycleSettings.from_account(account_state, account_modules)
    logging.info(
        "[SETTINGS] Home Base spam: %s",
        "ENABLED" if cycle_settings.home_base_spam else "DISABLED",
    )
    logging.info(
        "[SETTINGS] Builder Base spam: %s",
        "ENABLED" if cycle_settings.builder_base_spam else "DISABLED",
    )

    builder_callbacks = None
    if cycle_settings.builder_base_visit:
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

    # These wrappers read main's workflow names when the cycle calls them.
    def run_home_village_cycle(**progress):
        return run_farming_cycle(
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
            screen_recovery_step=recover_runtime_screen,
            **progress,
        )

    def run_builder_base_visit():
        return run_builder_base_workflow(
            account_state=account_state,
            save_account_state=state_store.save_account_state,
            navigate_to_builder_base=builder_callbacks.navigate_to_builder_base,
            attack_step=builder_attack_step,
            return_home_step=builder_callbacks.return_home_step,
            resource_gate_step=builder_callbacks.resource_gate_step,
            cancel_check=shutdown_event.is_set,
            logger=logging,
            attacks_enabled=cycle_settings.builder_base_attacks,
        )

    def collect_clan_capital():
        return collect_clan_capital_gold(
            project_dir=PROJECT,
            capture_frame_fn=managed_capture_screenshot_frame,
            tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y)),
            swipe_up=lambda: adb(
                "shell", "input", "swipe",
                "800", "650", "800", "350", "500", timeout=5,
            ),
            zoom_out=send_centered_pinch_zoom_out,
            cancel_check=shutdown_event.is_set,
            sleep=time.sleep,
            logger=logging,
        )

    def run_crafting(when):
        def capture():
            return managed_capture_screenshot_frame("crafting", timeout_seconds=5)

        if event_settings["crafting_event"]:
            logging.info("[CRAFTING] %s: checking the orders.", when)
            handle_late_reward()
        return run_crafting_check(
            enabled=event_settings["crafting_event"],
            capture=capture,
            tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y), timeout=5),
            zoom_out=send_centered_pinch_zoom_out,
            # Used once, only when the anvil is not visible.
            nudge_down=lambda: adb(
                "shell", "input", "swipe",
                "800", "350", "800", "650", "500", timeout=5,
            ),
            home_visible=lambda: (
                detect_home_village_combined(capture()).state
                == HOME_VILLAGE_VERIFICATION
            ),
            project_dir=PROJECT,
            log=logging.info,
            cancel_check=shutdown_event.is_set,
            sleep=time.sleep,
            save_problem_screen=lambda frame, reason: screenshot_debug_saver.save(
                frame,
                SCREENSHOTS / "debug" / (
                    f"crafting_{reason.replace(' ', '_')}_"
                    f"{datetime.now():%Y%m%d_%H%M%S}.png"
                ),
                reason=f"Crafting: {reason}",
            ),
        )

    def save_resource_report(**details):
        return save_resource_check_report(
            account_id=(
                application_state.get("last_active_account")
                if isinstance(application_state, dict)
                else None
            ) or account_state.get("account_id"),
            worker_number=WORKER_NUMBER,
            screenshots_dir=SCREENSHOTS,
            save_frame=screenshot_debug_saver.save,
            **details,
        )

    def save_builder_report(builder_result):
        return save_builder_return_report(
            builder_result,
            account_id=account_state.get("account_id"),
            worker_number=WORKER_NUMBER,
            screenshots_dir=SCREENSHOTS,
            capture_frame=capture_screenshot_frame,
        )

    cycle_outcome = SessionCycle(
        actions=CycleActions(
            run_farming_cycle=run_home_village_cycle,
            run_builder_base=run_builder_base_visit,
            collect_clan_capital=collect_clan_capital,
            run_crafting=run_crafting,
            capture_frame=managed_capture_screenshot_frame,
            read_resources=read_and_report_player_resources,
            save_resource_report=save_resource_report,
            save_builder_return_report=save_builder_report,
            mark_camera_prepared=home_village_callbacks.mark_startup_camera_prepared,
            mark_camera_unprepared=(
                home_village_callbacks.mark_startup_camera_unprepared
            ),
            recover_screen=recover_runtime_screen,
            recover_resource_check=session_recovery.recover_resource_check,
            recovery_latched=lambda: screen_monitor.recovery_latched,
            require_gameplay_allowed=require_gameplay_allowed,
            wait_if_paused=wait_if_paused,
            next_account=lambda: (
                next_account(active_account, switch_accounts)
                if switching_enabled else None
            ),
            switch_account=lambda target: account_session.switch_with_recovery(
                target, switch_startup.identities,
            ),
            commit_switch=lambda target: account_session.commit_switch(target),
            stop_game=prepare_recovery_attempt,
            restart_game=lambda: run_startup_once(skip_force_stop=True),
            randint=lambda low, high: random.randint(low, high),
            sleep=lambda seconds: time.sleep(seconds),
            refresh_village_status=(
                refresh_dashboard_village_status
                if dashboard_status is not None else None
            ),
        ),
        settings=cycle_settings,
        account_state=account_state,
        save_account_state=(
            state_store.save_account_state if state_store is not None else None
        ),
        shutdown_event=shutdown_event,
        requested_stop_reason=requested_stop_reason,
        home_village_state=HOME_VILLAGE_VERIFICATION,
        progress_callback=operation_progress_callback,
    ).run()

    if cycle_outcome.end is CycleEnd.SHUTDOWN:
        return _complete_shutdown(shutdown_event, lifecycle, cycle_outcome.reason)
    if cycle_outcome.end is CycleEnd.SWITCHED:
        return _ACCOUNT_SWITCHED
    return 1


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
    # Finish or roll back a Load Profiles replacement that stopped partway
    # before this worker reads its profiles.
    recover_interrupted_profile_replacement(store)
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
