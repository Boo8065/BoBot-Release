
from __future__ import annotations

import os


def run_battle_workflow(
    project_dir,
    live_result,
    live_adb_tap,
    capture_screenshot,
    adb_path,
    device,
    screenshots,
    verify_home_village,
    require_home_village_verified,
    logger,
    require_monitor=False,
    resolve_post_return_screen=None,
    shutdown_requested=None,
    progress_callback=None,
    capture_screenshot_frame=None,
    on_home_village_unknown=None,
    stop_immediately=False,
    handle_popup=None,
):
    """Run battle monitoring, optionally resolving a Star Bonus screen."""

    if (
        on_home_village_unknown is not None
        and not callable(on_home_village_unknown)
    ):
        raise TypeError("on_home_village_unknown must be callable or None")

    if live_result is None:
        if require_monitor:
            raise RuntimeError(
                "Farming mode requires a valid live deployment result."
            )
        return None

    monitor_enabled = (
        require_monitor
        or os.environ.get("BOBOT_ENABLE_BATTLE_MONITOR") == "1"
    )

    if not monitor_enabled:
        logger.info(
            "[BATTLE MONITOR] Disabled. "
            "Returning control after live deployment."
        )
        return None

    if live_result.attack_started_at is None:
        raise RuntimeError(
            "Battle monitor refused to start: "
            "attack start timestamp is missing."
        )

    from attack.hv_attack.execution.battle_monitor import (
        run_battle_monitor,
    )
    from core.screen_state.coordinator import STAR_BONUS_REWARD_STATES
    from vision.home_village.star_bonus_detection import detect_star_bonus_screen
    from workflows.builder_base.builder_base_navigation import (
        detect_home_village_combined,
    )

    def post_return_ready(frame):
        reward = detect_star_bonus_screen(frame, project_dir)
        if reward.state in STAR_BONUS_REWARD_STATES:
            return True
        return (
            detect_home_village_combined(frame).state == "HOME_VILLAGE_CANDIDATE"
        )

    def verify_after_return_home():
        verification_kwargs = {}
        if capture_screenshot_frame is not None:
            verification_kwargs["capture_frame_fn"] = (
                lambda timeout: capture_screenshot_frame(
                    "hv_verify", timeout_seconds=timeout
                )
            )
        result = verify_home_village(
            str(adb_path),
            device,
            screenshots,
            timeout_seconds=10,
            poll_interval_seconds=1,
            settle_seconds=0.5,
            on_log=lambda message: logger.info("%s", message),
            **verification_kwargs,
        )
        if (
            getattr(result, "state", "UNKNOWN") != "HOME_VILLAGE_CANDIDATE"
            and on_home_village_unknown is not None
        ):
            recovered_result = on_home_village_unknown(result)
            if recovered_result is not None:
                result = recovered_result

        require_home_village_verified(result)
        return result

    progress = progress_callback or (lambda _event: None)
    progress("battle_monitor_started")

    monitor_result = run_battle_monitor(
        project_dir=project_dir,
        attack_started_at=live_result.attack_started_at,
        capture_screenshot=(
            capture_screenshot_frame
            if capture_screenshot_frame is not None
            else capture_screenshot
        ),
        tap=live_adb_tap,
        verify_home_village=verify_after_return_home,
        resolve_post_return_screen=resolve_post_return_screen,
        post_return_ready=post_return_ready,
        shutdown_requested=shutdown_requested,
        stop_immediately=stop_immediately,
        on_shutdown_deferred=lambda: progress("shutdown_deferred"),
        log=lambda message: logger.info("%s", message),
        **({"handle_popup": handle_popup} if handle_popup is not None else {}),
    )

    logger.info(
        "[BATTLE MONITOR] Result: success=%s polls=%d "
        "speed_up_tapped=%s return_home_center=%s "
        "verification=%s post_return_reason=%s",
        monitor_result.success,
        monitor_result.polls,
        monitor_result.speed_up_tapped,
        monitor_result.return_home_center,
        monitor_result.verification_state,
        monitor_result.post_return_reason,
    )

    if monitor_result.success:
        progress("battle_verified")

    return monitor_result
