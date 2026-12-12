"""Runtime callback construction for Home Village collection and attacks."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.runtime.lifecycle import ScoutingLimitReached, WorkflowCancelled

@dataclass(frozen=True)
class HomeVillageRuntimeCallbacks:
    resource_step: Callable[[], object]
    attack_step: Callable[[], object]
    battle_step: Callable[..., object]
    farming_battle_step: Callable[..., object]
    star_bonus_battle_step: Callable[..., object]
    post_battle_rewards_step: Callable[[object], object]
    star_bonus_step: Callable[..., object]
    mark_startup_camera_prepared: Callable[[], None]
    mark_startup_camera_unprepared: Callable[[], None]


def build_home_village_runtime_callbacks(
    *,
    project_dir: str | Path,
    adb_path: str | Path,
    device: str,
    screenshots_dir: str | Path,
    adb: Callable[..., object],
    capture_screenshot: Callable[..., object],
    capture_screenshot_frame: Callable[..., object],
    resource_workflow: Callable[..., object],
    validate_live_resources: Callable[..., object],
    resource_detection_result: object,
    build_one_per_resource_plan: Callable[..., object],
    collection_execution_result: object,
    execute_one_per_resource: Callable[..., object],
    read_player_resource_hud: Callable[..., object],
    save_player_resource_snapshot: Callable[..., object],
    attack_workflow: Callable[..., object],
    run_attack_button_sequence: Callable[..., object],
    timing_range_from_env: Callable[..., tuple[float, float]],
    human_pause: Callable[..., object],
    run_pre_attack_gestures: Callable[..., object],
    zoom_out: Callable[[], object],
    require_gameplay_allowed: Callable[[str], object],
    cancel_check: Callable[[], bool],
    operation_progress_callback: Callable[..., object] | None,
    save_scouting_diagnostic: Callable[..., object],
    battle_workflow: Callable[..., object],
    verify_home_village: Callable[..., object],
    require_home_village_verified: Callable[..., object],
    on_home_village_unknown: Callable[..., object],
    managed_resolve_post_return_screen: Callable[..., object],
    post_battle_rewards_workflow: Callable[..., object],
    managed_verify_home_village: Callable[..., object],
    star_bonus_manager: Callable[..., object],
    observe_screen: Callable[..., object],
    home_village_state: str,
    ranked_enabled: bool = False,
    troop_requests_enabled: bool = False,
    troop_donation_enabled: bool = False,
    verify_star_bonus_post_return_home: Callable[..., object] | None = None,
    stop_immediately: bool = False,
    handle_late_reward: Callable[[], None] | None = None,
    handle_battle_popup: Callable[..., bool] | None = None,
    logger: object = None,
    sleep: Callable[[float], None] = time.sleep,
) -> HomeVillageRuntimeCallbacks:
    """Bind existing workflow functions to the Home Village runtime.

    Farming sequence and Star Bonus/reward ordering remain in
    ``run_farming_cycle``; these callbacks only adapt its collection and
    attack steps to configured services.
    """
    root = Path(project_dir)
    screenshot_root = Path(screenshots_dir)
    log = logger if logger is not None else logging
    startup_camera_prepared = True
    popup_kwargs = (
        {"handle_popup": handle_battle_popup}
        if handle_battle_popup is not None
        else {}
    )

    def mark_startup_camera_prepared():
        nonlocal startup_camera_prepared
        startup_camera_prepared = True

    def mark_startup_camera_unprepared():
        nonlocal startup_camera_prepared
        startup_camera_prepared = False

    def resource_step():
        nonlocal startup_camera_prepared
        if cancel_check():
            raise WorkflowCancelled("Resource workflow cancelled")

        require_gameplay_allowed("resource collection")

        # Startup already performed its two zoom gestures. Later collection
        # passes follow a verified return to Home Village.
        if startup_camera_prepared:
            log.info("[ZOOM] Using camera prepared during verified startup.")
        else:
            log.info(
                "[ZOOM] Applying two Home Village pinch-out gestures "
                "before resource collection."
            )
            zoom_min, zoom_max = timing_range_from_env(
                "BOBOT_ZOOM_PAUSE", 1.0, 2.5
            )
            human_pause(
                "before post-battle resource zoom-out",
                min_seconds=zoom_min,
                max_seconds=zoom_max,
                log=lambda message: log.info("%s", message),
                cancel_check=cancel_check,
            )
            if cancel_check():
                raise WorkflowCancelled("Resource workflow cancelled")

            zoom_gesture_count = 2
            for zoom_index in range(1, zoom_gesture_count + 1):
                if cancel_check():
                    raise WorkflowCancelled("Resource workflow cancelled")
                if handle_late_reward is not None:
                    handle_late_reward()
                log.info(
                    "[ZOOM] Sending post-battle pinch gesture %d/%d",
                    zoom_index,
                    zoom_gesture_count,
                )
                zoom_out()
                if cancel_check():
                    raise WorkflowCancelled("Resource workflow cancelled")
                if zoom_index < zoom_gesture_count:
                    sleep(0.2)
                    if cancel_check():
                        raise WorkflowCancelled("Resource workflow cancelled")

        startup_camera_prepared = False
        if handle_late_reward is not None:
            handle_late_reward()
        return resource_workflow(
            adb_path=adb_path,
            device=device,
            screenshots=screenshot_root,
            project=root,
            adb=adb,
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            validate_live_resources=validate_live_resources,
            ResourceDetectionResult=resource_detection_result,
            build_one_per_resource_plan=build_one_per_resource_plan,
            CollectionExecutionResult=collection_execution_result,
            execute_one_per_resource=execute_one_per_resource,
            read_player_resource_hud=read_player_resource_hud,
            save_player_resource_snapshot=save_player_resource_snapshot,
            logger=log,
            cancel_check=cancel_check,
        )

    def attack_step():
        nonlocal startup_camera_prepared
        require_gameplay_allowed("new attack")
        startup_camera_prepared = False
        attack_result = attack_workflow(
            project=root,
            adb=adb,
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            run_attack_button_sequence=run_attack_button_sequence,
            timing_range_from_env=timing_range_from_env,
            human_pause=human_pause,
            run_pre_attack_gestures=run_pre_attack_gestures,
            send_centered_pinch_zoom_out=zoom_out,
            logger=log,
            cancel_check=cancel_check,
            progress_callback=operation_progress_callback,
            save_scouting_diagnostic=save_scouting_diagnostic,
            ranked_enabled=ranked_enabled,
            troop_requests_enabled=troop_requests_enabled,
            troop_donation_enabled=troop_donation_enabled,
            **popup_kwargs,
        )
        if isinstance(attack_result, dict):
            scout_result = attack_result.get("scout_result")
            if getattr(scout_result, "limit_reached", False) is True:
                raise ScoutingLimitReached(scout_result.villages_checked)
        return attack_result

    def battle_step(attack_result, resolve_post_return_screen=None):
        return battle_workflow(
            project_dir=root,
            live_result=attack_result["live_result"],
            live_adb_tap=attack_result["live_adb_tap"],
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            adb_path=adb_path,
            device=device,
            screenshots=screenshot_root,
            verify_home_village=verify_home_village,
            require_home_village_verified=require_home_village_verified,
            logger=log,
            require_monitor=True,
            on_home_village_unknown=on_home_village_unknown,
            resolve_post_return_screen=resolve_post_return_screen,
            shutdown_requested=cancel_check,
            stop_immediately=stop_immediately,
            progress_callback=operation_progress_callback,
            **popup_kwargs,
        )

    def farming_battle_step(attack_result):
        # Ordinary farming attacks use the managed post-return resolver.
        return battle_step(
            attack_result,
            resolve_post_return_screen=managed_resolve_post_return_screen,
        )

    def star_bonus_battle_step(attack_result, star_bonus_resolver):
        """Resolve the post-return screen through the Star Bonus workflow."""
        return battle_step(
            attack_result,
            resolve_post_return_screen=star_bonus_resolver,
        )

    def post_battle_rewards_step(battle_result):
        screenshot = getattr(battle_result, "post_return_frame", None)
        if screenshot is None:
            screenshot = getattr(battle_result, "post_return_screenshot", None)
        if screenshot is None:
            raise RuntimeError(
                "Battle monitor supplied no post-return screenshot."
            )

        result = post_battle_rewards_workflow(
            project_dir=root,
            screenshot_path=screenshot,
            initial_state=battle_result.verification_state,
            tap=lambda x, y: adb(
                "shell", "input", "tap", str(x), str(y)
            ),
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            verify_home_village=managed_verify_home_village,
            sleep=sleep,
            log=lambda message: log.info("%s", message),
        )
        if (
            getattr(result, "success", False)
            and getattr(result, "resulting_state", None)
            == home_village_state
            and operation_progress_callback is not None
        ):
            operation_progress_callback("post_battle_rewards_completed")
        return result

    def star_bonus_step(*, max_attacks=None):
        require_gameplay_allowed("Star Bonus phase")
        log.info("[STAR BONUS] Starting Star Bonus before resource collection.")

        return star_bonus_manager(
            project_dir=root,
            attack_step=attack_step,
            battle_step=star_bonus_battle_step,
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            verify_home_village=managed_verify_home_village,
            tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y)),
            sleep=sleep,
            logger=log,
            cancel_check=cancel_check,
            observe_screen=observe_screen,
            max_attacks=max_attacks,
            verify_post_return_home=verify_star_bonus_post_return_home,
        )

    return HomeVillageRuntimeCallbacks(
        resource_step=resource_step,
        attack_step=attack_step,
        battle_step=battle_step,
        farming_battle_step=farming_battle_step,
        star_bonus_battle_step=star_bonus_battle_step,
        post_battle_rewards_step=post_battle_rewards_step,
        star_bonus_step=star_bonus_step,
        mark_startup_camera_prepared=mark_startup_camera_prepared,
        mark_startup_camera_unprepared=mark_startup_camera_unprepared,
    )
