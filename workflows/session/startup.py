import subprocess
import time

from core.runtime.lifecycle import WorkflowCancelled
from version import BUILD_ID


class StartupCancelled(WorkflowCancelled):
    """Raised when startup is stopped by a cooperative shutdown request."""


class StartupScreenUnverified(RuntimeError):
    """Startup could not verify the current game screen."""


def _check_cancelled(cancel_check):
    if cancel_check is not None and cancel_check():
        raise StartupCancelled("Startup cancelled")


def _run_wait(wait_until, policy, check, cancel_check):
    if cancel_check is None:
        return wait_until(policy, check)
    return wait_until(policy, check, cancel_check=cancel_check)


def stop_game_process(
    *,
    package,
    adb,
    WaitPolicy,
    wait_until,
    logger,
    cancel_check=None,
):
    """Force-stop the game and verify that its process has exited."""
    logger.info("[ACTION] Restarting Clash of Clans: force-stop")
    _check_cancelled(cancel_check)
    adb("shell", "am", "force-stop", package, timeout=10)
    _check_cancelled(cancel_check)

    logger.info("[TIMING] Waiting for Clash of Clans process to exit")
    process_exit_policy = WaitPolicy(
        name="Clash of Clans process exit",
        timeout_seconds=5,
        poll_interval_seconds=0.5,
        settle_seconds=0,
    )

    def game_process_running(timeout=10):
        try:
            result = adb("shell", "pidof", package, timeout=timeout)
            return bool(result.stdout.strip())
        except RuntimeError as exc:
            message = str(exc).strip()
            if not message:
                raise
            if "no such process" in message.lower():
                return False
            raise

    exit_result = _run_wait(
        wait_until,
        process_exit_policy,
        lambda timeout=10: not game_process_running(timeout=timeout),
        cancel_check,
    )

    if getattr(exit_result, "cancelled", False) is True:
        raise StartupCancelled(
            "Startup cancelled during process-exit wait"
        )

    _check_cancelled(cancel_check)

    if not exit_result.success:
        raise RuntimeError(
            "Clash of Clans process did not exit after force-stop. "
            "Stopped without requesting another launch."
        )

    logger.info("[RESULT] Clash of Clans process exit verified")
    _check_cancelled(cancel_check)


def _run_human_pause(
    human_pause, label, *, min_seconds, max_seconds, log, cancel_check
):
    if cancel_check is None:
        return human_pause(
            label,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            log=log,
        )
    return human_pause(
        label,
        min_seconds=min_seconds,
        max_seconds=max_seconds,
        log=log,
        cancel_check=cancel_check,
    )


def _interruptible_sleep(duration, sleep, cancel_check):
    if cancel_check is None:
        sleep(duration)
        return

    remaining = duration
    interval = 0.05

    while remaining > 0:
        _check_cancelled(cancel_check)
        step = min(interval, remaining)
        sleep(step)
        remaining -= step

    _check_cancelled(cancel_check)


def run_startup_workflow(
    *,
    adb_path,
    device,
    package,
    activity,
    screenshots,
    adb,
    connected,
    WaitPolicy,
    wait_until,
    foreground_activity,
    capture_screenshot,
    capture_screenshot_frame=None,
    classify_startup_screen=None,
    detect_home_village_candidate=None,
    handle_startup_rewards=None,
    handle_startup_popup=None,
    verify_home_village,
    require_home_village_verified,
    timing_range_from_env,
    human_pause,
    send_centered_pinch_zoom_out,
    sleep,
    logger,
    cancel_check=None,
    monotonic=None,
    observe_screen=None,
    skip_force_stop=False,
    reuse_foreground=False,
    try_builder_base_return=None,
):
    """Run the bounded startup and Home Village verification workflow."""

    clock = monotonic if monotonic is not None else time.monotonic

    def report_screen(status, *, observed_screen=None, reason=""):
        if observe_screen is None:
            return None

        return observe_screen(
            status,
            workflow="startup",
            operation="startup_preflight",
            observed_screen=observed_screen,
            reason=reason,
        )

    logger.info(
        "Starting BoBot - Build %s (RAM-First Screenshot Infrastructure)",
        BUILD_ID,
    )
    _check_cancelled(cancel_check)

    if not adb_path.is_file():
        raise FileNotFoundError(f"ADB not found: {adb_path}")

    is_connected = connected()
    _check_cancelled(cancel_check)
    if not is_connected:
        raise RuntimeError(f"{device} is not connected")

    logger.info("[ACTION] ADB connection verified")

    packages = adb(
        "shell", "pm", "list", "packages", package
    ).stdout.splitlines()
    _check_cancelled(cancel_check)

    if f"package:{package}" not in packages:
        raise RuntimeError(f"Game package not found: {package}")

    logger.info("[ACTION] Clash of Clans installation verified")

    # Normal startup stops the old process. Recovery may have already
    # stopped it and verified process exit before its randomized delay.
    if reuse_foreground:
        already_foreground = bool(foreground_activity())
        _check_cancelled(cancel_check)
    else:
        already_foreground = False

    if reuse_foreground:
        logger.info("[STARTUP] Checking the current game without force-stopping it.")
    elif skip_force_stop:
        logger.info(
            "[RECOVERY] Process exit was already verified; "
            "skipping duplicate force-stop."
        )
        _check_cancelled(cancel_check)
    else:
        stop_game_process(
            package=package,
            adb=adb,
            WaitPolicy=WaitPolicy,
            wait_until=wait_until,
            logger=logger,
            cancel_check=cancel_check,
        )

    if not already_foreground:
        logger.info("[ACTION] Requesting Clash of Clans launch")

        # Resolve the installed launcher activity.
        launch = None
        resolved_activity = ""

        try:
            resolved = adb(
                "shell", "cmd", "package", "resolve-activity",
                "--brief", "-c", "android.intent.category.LAUNCHER",
                package, timeout=10,
            )
            for line in resolved.stdout.splitlines():
                candidate = line.strip()
                if candidate.startswith(package + "/"):
                    resolved_activity = candidate
        except RuntimeError as exc:
            logger.warning("[LAUNCH] Activity resolution failed: %s", exc)

        _check_cancelled(cancel_check)

        # Use the resolved activity first, with the known activity as fallback.
        component = resolved_activity or f"{package}/{activity}"
        logger.info("[LAUNCH] Starting activity: %s", component)

        try:
            launch = adb(
                "shell", "am", "start", "-n", component, timeout=10,
            )
            for line in launch.stdout.splitlines():
                logger.info("[LAUNCH] %s", line)
        except RuntimeError as exc:
            logger.warning("[LAUNCH] Primary launch failed: %s", exc)

        _check_cancelled(cancel_check)

        if launch is None:
            # Fallback for environments where am start fails.
            logger.warning("[LAUNCH] Trying monkey launcher fallback")
            launch = adb(
                "shell", "monkey", "-p", package, "-c",
                "android.intent.category.LAUNCHER", "1", timeout=10,
            )
            for line in launch.stdout.splitlines():
                logger.info("[LAUNCH] %s", line)

        _check_cancelled(cancel_check)

    # ACTION CONTRACT:
    # Each foreground check is bounded by the ADB command timeout.
    # Overall wait: at most 10 seconds, including settling.
    # Expected result: Clash of Clans is the resumed activity twice.
    # Recovery: capture diagnostics if possible and stop safely.
    policy = WaitPolicy(
        name="Clash of Clans foreground",
        timeout_seconds=10,
        poll_interval_seconds=1,
        settle_seconds=0.5,
    )

    result = _run_wait(
        wait_until, policy, foreground_activity, cancel_check
    )
    if getattr(result, "cancelled", False) is True:
        raise StartupCancelled(
            "Startup cancelled during foreground wait"
        )
    _check_cancelled(cancel_check)

    if not result.success:
        logger.error(
            "[RECOVERY] Launch verification failed: %s",
            result.reason,
        )
        try:
            capture_screenshot("launch_timeout")
        except Exception:
            logger.exception("[RECOVERY] Screenshot capture failed")

        raise StartupScreenUnverified(
            "Clash of Clans foreground state was not verified. "
            "Stopped without further game actions."
        )

    logger.info("[RESULT] Foreground activity: %s", result.value)
    _check_cancelled(cancel_check)

    # Avoid a fixed loading delay. Let the readiness checks determine
    # when the game has actually reached the Home Village.
    logger.info(
        "[LOADING] Starting reward-screen preflight and "
        "Home Village verification without a fixed delay."
    )
    _check_cancelled(cancel_check)

    # ACTION CONTRACT:
    # Timeout: 30 seconds for reward-screen readiness polling.
    # Capture immediately, then poll using fresh RAM frames every 0.5 seconds.
    # Each capture is bounded by the remaining time, capped at 10 seconds.
    # Recovery: no reward detection means independent Home Village verification.
    # The screenshot is captured in RAM and is not saved to disk.
    if (
        capture_screenshot_frame is not None
        and classify_startup_screen is not None
    ):
        _check_cancelled(cancel_check)

        preflight_timeout_seconds = 30.0
        preflight_poll_interval_seconds = 0.5

        startup_screen = None
        startup_frame = None
        startup_state = "UNKNOWN"
        startup_source = "UNKNOWN"
        startup_score = 0.0
        startup_reason = "No classification completed."
        attempt = 0
        confirmed_screen = None

        def finish_if_home_candidate():
            if detect_home_village_candidate is None:
                return None
            candidate = detect_home_village_candidate(startup_frame)
            if getattr(candidate, "state", None) != "HOME_VILLAGE_CANDIDATE":
                return None
            logger.info(
                "[STARTUP] Home Village indicators matched during preflight. "
                "Proceeding to independent verification."
            )
            return candidate

        def check_reward_screen(remaining):
            nonlocal startup_screen
            nonlocal startup_frame
            nonlocal startup_state
            nonlocal startup_source
            nonlocal startup_score
            nonlocal startup_reason
            nonlocal attempt
            nonlocal confirmed_screen


            if confirmed_screen is not None:
                return confirmed_screen


            _check_cancelled(cancel_check)

            # Do not launch ADB with an unusably short deadline.
            # The last valid NO_REWARD_SCREEN classification remains
            # available for the normal post-window Home Village check.
            if remaining < 1.0:
                logger.info(
                    "[STARTUP] Skipping final reward-screen preflight "
                    "capture: only %.2fs remain in the readiness window.",
                    remaining,
                )
                return None

            attempt += 1
            capture_timeout = min(10.0, remaining)

            logger.info(
                "[STARTUP] Capturing fresh RAM screenshot for "
                "reward-screen preflight (capture %d).",
                attempt,
            )

            try:
                startup_frame = capture_screenshot_frame(
                    "startup_screen_preflight",
                    timeout_seconds=capture_timeout,
                )
            except subprocess.TimeoutExpired as exc:
                report_screen(
                    "capture_failed",
                    reason=f"Startup screenshot timed out: {exc}",
                )
                _check_cancelled(cancel_check)
                raise
            except Exception as exc:
                report_screen(
                    "capture_failed",
                    reason=f"Startup screenshot capture failed: {exc}",
                )
                raise

            _check_cancelled(cancel_check)

            try:
                startup_screen = classify_startup_screen(startup_frame)
            except Exception as exc:
                report_screen(
                    "unknown",
                    reason=f"Startup screen classification failed: {exc}",
                )
                raise

            _check_cancelled(cancel_check)

            startup_state = str(
                getattr(startup_screen, "state", "UNKNOWN")
            )
            startup_source = str(
                getattr(startup_screen, "source", "UNKNOWN")
            )
            startup_score = float(
                getattr(startup_screen, "score", 0.0) or 0.0
            )
            startup_reason = str(
                getattr(startup_screen, "reason", "No reason supplied.")
            )

            supported_startup_states = {
                "FIRST_CHEST",
                "SECOND_CHEST",
                "REWARD_SCREEN",
            }

            if startup_state in supported_startup_states:
                report_screen(
                    "recognized",
                    observed_screen=startup_state,
                    reason=startup_reason,
                )
            else:
                report_screen(
                    "unknown",
                    reason=(
                        f"Startup preflight did not positively identify "
                        f"a supported screen: {startup_state}. "
                        f"{startup_reason}"
                    ),
                )

            logger.info(
                "[STARTUP] Preflight capture %d: %s "
                "(source=%s, score=%.3f): %s",
                attempt,
                startup_state,
                startup_source,
                startup_score,
                startup_reason,
            )

            if startup_state == "NO_REWARD_SCREEN":
                if handle_startup_popup is None:
                    return finish_if_home_candidate()

                _check_cancelled(cancel_check)

                popup_started_at = clock()

                def capture_popup_verification_frame(label):
                    elapsed = max(0.0, clock() - popup_started_at)
                    capture_remaining = remaining - elapsed

                    if capture_remaining <= 0:
                        raise subprocess.TimeoutExpired(
                            ["adb", "screencap"],
                            max(0.0, capture_remaining),
                        )

                    return capture_screenshot_frame(
                        label,
                        timeout_seconds=min(10.0, capture_remaining),
                    )

                popup_result = handle_startup_popup(
                    startup_frame,
                    remaining,
                    capture_popup_verification_frame,
                )

                _check_cancelled(cancel_check)

                if popup_result is None:
                    return finish_if_home_candidate()

                if getattr(popup_result, "error", False):
                    raise RuntimeError(
                        "Startup popup detection failed; "
                        "screen state is uncertain."
                    )

                if not getattr(popup_result, "recognized", False):
                    return finish_if_home_candidate()

                if not getattr(popup_result, "dismissed", False):
                    raise RuntimeError(
                        "Startup popup was recognized but dismissal "
                        "could not be verified: "
                        f"{getattr(popup_result, 'reason', 'No reason supplied.')}"
                    )

                fresh_frame = getattr(
                    popup_result,
                    "verification_frame",
                    None,
                )

                if fresh_frame is None:
                    raise RuntimeError(
                        "Startup popup dismissal returned no fresh "
                        "verification frame."
                    )

                # Reclassify the fresh frame: Star Bonus still has priority.
                startup_frame = fresh_frame
                startup_screen = classify_startup_screen(startup_frame)

                _check_cancelled(cancel_check)

                startup_state = str(
                    getattr(startup_screen, "state", "UNKNOWN")
                )
                startup_source = str(
                    getattr(startup_screen, "source", "UNKNOWN")
                )
                startup_score = float(
                    getattr(startup_screen, "score", 0.0) or 0.0
                )
                startup_reason = str(
                    getattr(
                        startup_screen,
                        "reason",
                        "No reason supplied.",
                    )
                )

                if startup_state in {
                    "FIRST_CHEST",
                    "SECOND_CHEST",
                    "REWARD_SCREEN",
                }:
                    report_screen(
                        "recognized",
                        observed_screen=startup_state,
                        reason=startup_reason,
                    )
                else:
                    report_screen(
                        "unknown",
                        reason=(
                            "Post-popup fresh frame did not positively "
                            f"identify a supported screen: {startup_state}. "
                            f"{startup_reason}"
                        ),
                    )

                logger.info(
                    "[STARTUP] Post-popup fresh-frame classification: "
                    "%s (source=%s, score=%.3f): %s",
                    startup_state,
                    startup_source,
                    startup_score,
                    startup_reason,
                )

                if startup_state == "NO_REWARD_SCREEN":
                    return finish_if_home_candidate()

                confirmed_screen = startup_screen
                return confirmed_screen

            confirmed_screen = startup_screen
            return confirmed_screen

        preflight_policy = WaitPolicy(
            name="startup reward-screen preflight",
            timeout_seconds=preflight_timeout_seconds,
            poll_interval_seconds=preflight_poll_interval_seconds,
            settle_seconds=0,
        )

        preflight_result = wait_until(
            preflight_policy,
            check_reward_screen,
            cancel_check=cancel_check,
            monotonic=clock,
            sleep=sleep,
            propagate_check_exceptions=True,
        )

        if getattr(preflight_result, "cancelled", False) is True:
            raise StartupCancelled(
                "Startup cancelled during reward-screen preflight"
            )

        _check_cancelled(cancel_check)

        if startup_state == "NO_REWARD_SCREEN":
            if not preflight_result.success:
                logger.info(
                    "[STARTUP] No supported reward screen detected within "
                    "the %.1f-second readiness window. Proceeding to "
                    "independent Home Village verification.",
                    preflight_timeout_seconds,
                )
        else:
            if handle_startup_rewards is None:
                raise RuntimeError(
                    "Startup stopped: a reward screen was identified but "
                    "no startup reward handler is configured "
                    f"({startup_state}). {startup_reason}"
                )

            supported_states = {
                "FIRST_CHEST",
                "SECOND_CHEST",
                "REWARD_SCREEN",
            }
            if startup_state not in supported_states:
                raise StartupScreenUnverified(
                    "Startup stopped: unsupported or ambiguous reward state "
                    f"({startup_state}). {startup_reason}"
                )

            _check_cancelled(cancel_check)
            logger.info(
                "[STARTUP] Resolving positively identified reward screen: %s",
                startup_state,
            )
            reward_result = handle_startup_rewards(
                startup_screen,
                startup_frame,
            )
            _check_cancelled(cancel_check)

            if (
                reward_result is None
                or getattr(reward_result, "success", False) is not True
                or getattr(reward_result, "resulting_state", None)
                != "HOME_VILLAGE_CANDIDATE"
            ):
                raise StartupScreenUnverified(
                    "Startup reward handling did not finish at verified "
                    "Home Village. No further startup actions will be issued."
                )

            logger.info(
                "[STARTUP] Reward sequence completed; performing a fresh, "
                "independent Home Village verification."
            )

    verification_kwargs = {
        "timeout_seconds": 10,
        "poll_interval_seconds": 1,
        "settle_seconds": 0.5,
        "on_log": lambda message: logger.info("%s", message),
    }

    if capture_screenshot_frame is not None:
        verification_kwargs["capture_frame_fn"] = (
            lambda timeout: capture_screenshot_frame(
                "startup_hv_verify",
                timeout_seconds=timeout,
            )
        )

    def verify_home():
        return verify_home_village(str(adb_path), device, screenshots, **verification_kwargs)

    hv_result = verify_home()
    _check_cancelled(cancel_check)
    if getattr(hv_result, "state", None) != "HOME_VILLAGE_CANDIDATE" and try_builder_base_return is not None:
        logger.info("[STARTUP] Home Village unverified. Checking for Builder Base before recovery.")
        if try_builder_base_return():
            _check_cancelled(cancel_check)
            hv_result = verify_home()

    if getattr(hv_result, "state", None) == "HOME_VILLAGE_CANDIDATE":
        report_screen(
            "recognized",
            observed_screen="HOME_VILLAGE_CANDIDATE",
            reason=getattr(hv_result, "reason", ""),
        )
    else:
        report_screen(
            "unknown",
            reason=(
                "Independent Home Village verification did not "
                f"confirm the expected screen: "
                f"{getattr(hv_result, 'state', 'UNKNOWN')}. "
                f"{getattr(hv_result, 'reason', '')}"
            ),
        )

    _check_cancelled(cancel_check)

    logger.info(
        "[RESULT] Home Village state=%s attempts=%d elapsed=%.2fs "
        "attack=%s (%.3f) townhall=%s level=%s (%.3f) reason=%s",
        hv_result.state,
        hv_result.attempts,
        hv_result.elapsed_seconds,
        hv_result.attack_state,
        hv_result.attack_score,
        hv_result.townhall_state,
        hv_result.townhall_level,
        hv_result.townhall_score,
        hv_result.reason,
    )

    try:
        require_home_village_verified(hv_result)
    except RuntimeError as exc:
        raise StartupScreenUnverified(str(exc)) from exc
    _check_cancelled(cancel_check)

    # ACTION CONTRACT:
    # Two pinch gestures, each with a 5-second subprocess timeout.
    # Expected result: request practical zoom-out without screenshot validation.
    # Recovery: any gesture error stops startup before resource validation.
    logger.info("[ZOOM] Starting bounded unverified zoom-out sequence")
    zoom_min, zoom_max = timing_range_from_env(
        "BOBOT_ZOOM_PAUSE", 1.0, 2.5
    )
    _run_human_pause(
        human_pause,
        "before zoom-out sequence",
        min_seconds=zoom_min,
        max_seconds=zoom_max,
        log=lambda message: logger.info("%s", message),
        cancel_check=cancel_check,
    )
    _check_cancelled(cancel_check)
    max_zoom_gestures = 2

    for zoom_index in range(1, max_zoom_gestures + 1):
        _check_cancelled(cancel_check)
        logger.info(
            "[ZOOM] Sending pinch gesture %d/%d",
            zoom_index, max_zoom_gestures
        )
        send_centered_pinch_zoom_out()
        _check_cancelled(cancel_check)
        if zoom_index < max_zoom_gestures:
            _interruptible_sleep(0.2, sleep, cancel_check)

    logger.info(
        "[ZOOM] Sent %d pinch gestures; zoom level was not validated.",
        max_zoom_gestures
    )

    logger.info(
        "Build %s startup gate passed: foreground and Home Village verified.",
        BUILD_ID
    )

    _check_cancelled(cancel_check)
    return hv_result
