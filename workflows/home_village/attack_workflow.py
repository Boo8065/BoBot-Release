"""Attack entry, scouting, planning, and deployment orchestration."""

import os
from pathlib import Path

from core.runtime.lifecycle import WorkflowCancelled
from core.state.state_models import DEFAULT_MAX_SCOUT_VILLAGES

RANKED_ARMY_BAR_RETRIES = 3
ARMY_BAR_EDGE_TOLERANCE_PX = 2
ARMY_BAR_BORDER_VARIANCE_PX = 12


def _same_army_bar_layout(previous, current):
    """Recognize the same ordered cards when a detector picks a nearby side edge."""
    if not previous or not current or len(previous) != len(current):
        return False
    for (old_left, old_top, old_right, old_bottom), (left, top, right, bottom) in zip(previous, current):
        left_shift = abs(old_left - left)
        right_shift = abs(old_right - right)
        if max(abs(old_top - top), abs(old_bottom - bottom)) > ARMY_BAR_EDGE_TOLERANCE_PX:
            return False
        if max(left_shift, right_shift) <= ARMY_BAR_EDGE_TOLERANCE_PX:
            continue
        if (
            min(left_shift, right_shift) > ARMY_BAR_EDGE_TOLERANCE_PX
            or max(left_shift, right_shift) > ARMY_BAR_BORDER_VARIANCE_PX
        ):
            return False
        overlap = min(old_right, right) - max(old_left, left)
        span = max(old_right, right) - min(old_left, left)
        if 10 * overlap < 9 * span:
            return False
    return True


def _resolve_scouting_inventory_source(scout_result):
    """Prefer a valid accepted RAM frame, with a verified path fallback."""
    from vision.common.image_input import is_image_frame

    frame = getattr(scout_result, "screenshot_frame", None)
    if (
        is_image_frame(frame)
        and frame.size > 0
        and frame.dtype.name == "uint8"
        and frame.ndim == 3
        and frame.shape == (900, 1600, 3)
    ):
        return frame, "RAM frame"

    screenshot_value = getattr(scout_result, "screenshot_path", "")
    if not screenshot_value:
        raise RuntimeError(
            "Qualified target has neither a valid RAM frame "
            "nor a screenshot path."
        )

    screenshot_path = Path(screenshot_value)
    if not screenshot_path.is_file() or screenshot_path.stat().st_size == 0:
        raise RuntimeError(
            "Qualified target screenshot is missing or empty: "
            f"{screenshot_path}"
        )
    return screenshot_path, str(screenshot_path)


def run_attack_workflow(
    *,
    project,
    adb,
    capture_screenshot,
    run_attack_button_sequence,
    capture_screenshot_frame=None,
    timing_range_from_env,
    human_pause,
    run_pre_attack_gestures,
    send_centered_pinch_zoom_out,
    logger,
    cancel_check=None,
    progress_callback=None,
    save_scouting_diagnostic=None,
    ranked_enabled=False,
    troop_requests_enabled=False,
    troop_donation_enabled=False,
    handle_popup=None,
):
    """Run the existing attack workflow using injected dependencies."""

    PROJECT = project
    logging = logger
    live_result = None
    live_adb_tap = None

    def save_army_diagnostic(source, reason):
        if save_scouting_diagnostic is None:
            return

        import cv2

        from vision.common.image_input import load_image

        try:
            frame = load_image(source, cv2.IMREAD_COLOR)
            if frame is None:
                logging.warning("[INVENTORY] Rejected Army Bar frame could not be loaded.")
                return
            save_scouting_diagnostic(frame, reason)
        except WorkflowCancelled:
            raise
        except Exception:
            logging.exception("[INVENTORY] Could not save the rejected Army Bar frame.")

    # ATTACK FLOW and scouting form one continuous attack-entry workflow.
    # Matchmaking and battlefield verification always precede scouting.
    logging.info(
        "[ATTACK WORKFLOW] Starting automatic matchmaking and attack preparation."
    )
    logging.warning(
        "[ATTACK FLOW] Starting automatic matchmaking taps and battlefield verification."
    )

    tap_min, tap_max = timing_range_from_env("BOBOT_TAP_DELAY", 0.6, 1.8)
    tap_number = 0

    def attack_flow_tap(x, y):
        nonlocal tap_number
        tap_number += 1
        pause_kwargs = {
            "min_seconds": tap_min,
            "max_seconds": tap_max,
            "log": lambda message: logging.info("%s", message),
        }
        if cancel_check is not None:
            pause_kwargs["cancel_check"] = cancel_check
        human_pause(f"before matchmaking tap {tap_number}", **pause_kwargs)

        if cancel_check is not None and cancel_check() is True:
            raise WorkflowCancelled(
                "Attack Flow cancelled before tap dispatch."
            )
        logging.info("[ATTACK FLOW] ADB tap once at (%d,%d)", x, y)
        adb("shell", "input", "tap", str(x), str(y), timeout=5)

    card_tap_min, card_tap_max = timing_range_from_env(
        "BOBOT_DONATION_TAP_DELAY", 0.15, 0.45
    )

    def attack_flow_card_tap(x, y):
        pause_kwargs = {
            "min_seconds": card_tap_min,
            "max_seconds": card_tap_max,
            "log": lambda message: logging.info("%s", message),
        }
        if cancel_check is not None:
            pause_kwargs["cancel_check"] = cancel_check
        human_pause("before donation card tap", **pause_kwargs)
        if cancel_check is not None and cancel_check() is True:
            raise WorkflowCancelled(
                "Attack Flow cancelled before donation card tap."
            )
        logging.info("[ATTACK FLOW] ADB donation card tap at (%d,%d)", x, y)
        adb("shell", "input", "tap", str(x), str(y), timeout=5)

    def attack_flow_swipe(x1, y1, x2, y2):
        if cancel_check is not None and cancel_check() is True:
            raise WorkflowCancelled(
                "Attack Flow cancelled before swipe dispatch."
            )
        logging.info(
            "[ATTACK FLOW] ADB swipe (%d,%d) -> (%d,%d)", x1, y1, x2, y2
        )
        adb(
            "shell", "input", "swipe",
            str(x1), str(y1), str(x2), str(y2), "500", timeout=5,
        )

    try:
        attack_flow_kwargs = {
            "project_dir": PROJECT,
            "capture_screenshot": capture_screenshot,
            "tap": attack_flow_tap,
            "log": lambda message: logging.info("%s", message),
            "threshold": 0.80,
            "transition_timeout_seconds": 12.0,
            "poll_interval_seconds": 0.5,
            "cancel_check": cancel_check,
            "save_diagnostic": save_scouting_diagnostic,
        }
        if capture_screenshot_frame is not None:
            attack_flow_kwargs["capture_screenshot_frame"] = (
                capture_screenshot_frame
            )
        if ranked_enabled:
            attack_flow_kwargs["ranked_enabled"] = True
        if troop_requests_enabled:
            attack_flow_kwargs["troop_requests_enabled"] = True
        if troop_donation_enabled:
            attack_flow_kwargs["troop_donation_enabled"] = True
            attack_flow_kwargs["swipe"] = attack_flow_swipe
            attack_flow_kwargs["card_tap"] = attack_flow_card_tap
        attack_flow_result = run_attack_button_sequence(
            **attack_flow_kwargs
        )
        logging.info(
            "[ATTACK FLOW] Sequence completed. battlefield_verified=%s; "
            "end_battle_score=%.3f; next_button_score=%.3f; surrender_score=%.3f; "
            "verification_screenshot=%s",
            attack_flow_result["battlefield_verified"],
            attack_flow_result["end_battle_score"],
            attack_flow_result["next_button_score"],
            attack_flow_result.get("surrender_score", 0.0),
            attack_flow_result["verification_screenshot"],
        )
        if not attack_flow_result["battlefield_verified"]:
            raise RuntimeError(
                "Attack flow returned without battlefield verification."
            )
        matchmaking_mode = attack_flow_result.get("matchmaking_mode", "farming")
        logging.info("[ATTACK FLOW] Battlefield verified (mode=%s).", matchmaking_mode)


    except WorkflowCancelled:
        logging.info("[ATTACK FLOW] Workflow cancellation received.")
        raise
    except Exception:
        logging.exception(
            "[ATTACK FLOW] Failed closed; no further gameplay actions"
        )
        raise
    from vision.scouting.scouting import ScoutingResult, run_scouting_loop

    verification_frame = attack_flow_result.get("verification_frame")
    verification_screenshot = attack_flow_result["verification_screenshot"]
    if matchmaking_mode == "ranked":
        scout_result = ScoutingResult(
            success=True,
            target_found=True,
            villages_checked=0,
            loot=None,
            reason="Ranked opponent verified by the Surrender button.",
            screenshot_path=verification_screenshot,
            screenshot_frame=verification_frame,
        )
        logging.info("[RANKED] Using the verified opponent for army planning.")
    else:
        def scouting_tap(x, y):
            logging.info("[SCOUT] ADB tap Next once at (%d,%d)", x, y)
            adb("shell", "input", "tap", str(x), str(y), timeout=5)
            return True

        scouting_kwargs = {
            "project_dir": PROJECT,
            "capture_screenshot": capture_screenshot,
            "tap": scouting_tap,
            "log": lambda message: logging.info("%s", message),
            "gold_min": int(os.environ.get("BOBOT_GOLD_THRESHOLD", "650000")),
            "elixir_min": int(os.environ.get("BOBOT_ELIXIR_THRESHOLD", "650000")),
            "dark_elixir_min": int(os.environ.get("BOBOT_DARK_ELIXIR_THRESHOLD", "0")),
            "max_villages": int(
                os.environ.get("BOBOT_MAX_SCOUT_VILLAGES", str(DEFAULT_MAX_SCOUT_VILLAGES))
            ),
            "transition_timeout_seconds": 60.0,
            "poll_interval_seconds": 0.5,
            "initial_screenshot": (
                verification_frame if verification_frame is not None
                else verification_screenshot
            ),
            "cancel_check": cancel_check,
        }
        if capture_screenshot_frame is not None:
            scouting_kwargs["capture_screenshot_frame"] = capture_screenshot_frame
        if save_scouting_diagnostic is not None:
            scouting_kwargs["save_diagnostic"] = save_scouting_diagnostic
        scout_result = run_scouting_loop(**scouting_kwargs)
        logging.info(
            "[SCOUT RESULT] success=%s target_found=%s villages=%d reason=%s",
            scout_result.success, scout_result.target_found,
            scout_result.villages_checked, scout_result.reason,
        )
    if getattr(scout_result, "cancelled", False) is True:
        raise WorkflowCancelled(
            "Scouting cancelled; no attack preparation or deployment started."
        )
    if not scout_result.success:
        raise RuntimeError("Scouting stopped safely: " + scout_result.reason)
    if scout_result.target_found:
        logging.info(
            "[ATTACK WORKFLOW] Target accepted. Starting read-only army recognition."
        )

        # Use the accepted battlefield frame for either matchmaking mode.
        from attack.hv_attack.attack_config import ATTACK_PROFILES
        from vision.army.army_bar_inventory_reader import read_army_bar
        from vision.army.inventory_planning import build_plan_from_inventory
        from vision.army.inventory_recognition import load_inventory_templates

        profile_key = os.environ.get("BOBOT_ATTACK_PROFILE", "").strip().lower()
        if profile_key not in ATTACK_PROFILES:
            raise RuntimeError(
                "Invalid or missing BOBOT_ATTACK_PROFILE. "
                "Set it explicitly to 'e_drag' or 'dragon'."
            )

        profile = ATTACK_PROFILES[profile_key]

        from attack.hv_attack.strategy_selection import create_attack_session

        attack_session = create_attack_session(
            profile.key,
            target_found=scout_result.target_found,
        )
        if attack_session.selected_strategy:
            logging.info(
                "[STRATEGY SELECTION] Selected once for this accepted base: %s",
                attack_session.selected_strategy,
            )
        else:
            logging.info(
                "[STRATEGY SELECTION] No E-Drag strategy selection "
                "required for %s.",
                profile.key,
            )
        logging.info(
            "[ATTACK CONFIG] Selected profile: %s (%s)",
            profile.key,
            profile.display_name,
        )
        inventory_source, inventory_source_description = (
            _resolve_scouting_inventory_source(scout_result)
        )
        # Loot stability does not guarantee that the army bar has finished
        # animating. Confirm the battlefield and wait for two consecutive
        # fresh army-bar frames with matching card boundaries before reading
        # identities. This prevents transient visual edges from becoming
        # phantom slots.
        import cv2

        from vision.army.army_bar_slot_discovery import discover_army_bar_slots
        from vision.common.image_input import load_image
        from vision.home_village.attack_flow_detection import (
            detect_button_template,
            detect_ranked_battlefield,
        )

        attack_assets = Path(PROJECT) / "assets" / "attack_button"
        previous_bounds = None
        settled_inventory_source = None
        last_inventory_frame = None
        for frame_number in range(1, 5):
            pause_kwargs = {
                "min_seconds": 0.45,
                "max_seconds": 0.65,
                "log": lambda message: logging.info("%s", message),
            }
            if cancel_check is not None:
                pause_kwargs["cancel_check"] = cancel_check
            human_pause(
                f"before army-bar settle capture {frame_number}",
                **pause_kwargs,
            )
            if cancel_check is not None and cancel_check():
                raise WorkflowCancelled(
                    "Cancelled while waiting for a stable army bar."
                )
            if capture_screenshot_frame is not None:
                candidate_source = capture_screenshot_frame(
                    f"army_bar_settle_{frame_number}"
                )
            else:
                candidate_source = capture_screenshot(
                    f"army_bar_settle_{frame_number}"
                )
            last_inventory_frame = candidate_source

            if matchmaking_mode == "ranked":
                battlefield_ready = detect_ranked_battlefield(
                    candidate_source, PROJECT, threshold=0.80
                ).found
            else:
                end_battle = detect_button_template(
                    candidate_source,
                    attack_assets / "end_battle.png",
                    0.80,
                )
                next_button = detect_button_template(
                    candidate_source,
                    attack_assets / "next_button.png",
                    0.80,
                )
                battlefield_ready = end_battle.found and next_button.found
            if not battlefield_ready:
                logging.info(
                    "[INVENTORY] Fresh frame %d/%d did not retain verified "
                    "battlefield indicators; waiting for another frame.",
                    frame_number,
                    4,
                )
                previous_bounds = None
                continue

            candidate_image = load_image(candidate_source, cv2.IMREAD_COLOR)
            discovery = discover_army_bar_slots(candidate_image)
            bounds = (
                tuple(slot.card_bounds for slot in discovery.slots)
                if discovery.accepted else None
            )
            logging.info(
                "[INVENTORY] Army-bar settle frame %d/%d: accepted=%s "
                "slots=%d reason=%s",
                frame_number,
                4,
                discovery.accepted,
                len(discovery.slots),
                discovery.reason,
            )
            if _same_army_bar_layout(previous_bounds, bounds):
                settled_inventory_source = candidate_source
                break
            if bounds is not None and previous_bounds is not None:
                logging.info("[INVENTORY] Army-bar bounds changed: previous=%s current=%s", previous_bounds, bounds)
            previous_bounds = bounds

        if settled_inventory_source is None:
            reason = (
                "Army-bar card boundaries did not remain stable across two "
                "fresh battlefield frames."
            )
            save_army_diagnostic(last_inventory_frame, reason)
            raise RuntimeError(reason)

        inventory_source = settled_inventory_source
        inventory_source_description = "settled fresh battlefield frame"
        logging.info(
            "[INVENTORY] Recognizing army bar from verified battlefield "
            "image source: %s",
            inventory_source_description,
        )

        templates = load_inventory_templates()
        inventory = read_army_bar(
            inventory_source,
            templates=templates,
            battlefield_verified=True,
            screenshot_fresh=True,
        )
        ranked_plan_rejection = None
        if matchmaking_mode == "ranked":
            from vision.home_village.attack_flow_detection import (
                detect_ranked_battlefield,
            )

            def ranked_inventory_rejection(inventory):
                if not inventory.accepted:
                    return "Army-bar recognition failed safely: " + inventory.reason
                candidate_plan = build_plan_from_inventory(
                    inventory,
                    profile,
                    battlefield_verified=True,
                    screenshot_fresh=True,
                )
                if not candidate_plan.accepted:
                    return "Attack planning rejected safely: " + "; ".join(candidate_plan.errors)
                return None

            ranked_plan_rejection = ranked_inventory_rejection(inventory)
            diagnostic_frame = inventory_source
            for retry in range(1, RANKED_ARMY_BAR_RETRIES + 1):
                if ranked_plan_rejection is None:
                    break
                if (
                    not inventory.accepted
                    and inventory.reason != "no plausible card rectangles detected"
                ):
                    break
                logging.info(
                    "[RANKED] Army not ready. Checking fresh frame %d/%d: %s",
                    retry, RANKED_ARMY_BAR_RETRIES, ranked_plan_rejection,
                )
                human_pause(
                    "before ranked army bar recheck",
                    min_seconds=0.4,
                    max_seconds=0.4,
                    log=logging.info,
                    cancel_check=cancel_check,
                )
                if cancel_check is not None and cancel_check():
                    raise WorkflowCancelled("Ranked army bar recheck cancelled.")
                if capture_screenshot_frame is not None:
                    retry_frame = capture_screenshot_frame("ranked_army_bar_recheck")
                else:
                    retry_frame = capture_screenshot("ranked_army_bar_recheck")
                if cancel_check is not None and cancel_check():
                    raise WorkflowCancelled("Ranked army bar recheck cancelled.")
                diagnostic_frame = retry_frame
                if not detect_ranked_battlefield(retry_frame, PROJECT).found:
                    logging.info("[RANKED] Surrender was not verified on the fresh frame.")
                    continue
                inventory = read_army_bar(
                    retry_frame,
                    templates=templates,
                    battlefield_verified=True,
                    screenshot_fresh=True,
                )
                inventory_source = retry_frame
                ranked_plan_rejection = ranked_inventory_rejection(inventory)

            if ranked_plan_rejection is not None:
                save_army_diagnostic(diagnostic_frame, f"Ranked army plan: {ranked_plan_rejection}")

        logging.info(
            "[INVENTORY RESULT] accepted=%s slots=%d reason=%s",
            inventory.accepted,
            len(inventory.slots),
            inventory.reason,
        )
        for item in inventory.slots:
            logging.info(
                "[INVENTORY SLOT] slot=%s identity=%s identity_verified=%s "
                "count=%s quantity_verified=%s state=%s anonymous_remaining=%s "
                "identity_reason=%s quantity_reason=%s",
                item.slot_id,
                item.troop_type,
                item.verified,
                item.count,
                item.quantity_verified,
                item.availability_state,
                item.anonymous_remaining,
                item.reason,
                item.quantity_reason,
            )

        if ranked_plan_rejection is not None:
            raise RuntimeError(ranked_plan_rejection)
        if not inventory.accepted:
            reason = "Army-bar recognition failed safely: " + inventory.reason
            save_army_diagnostic(inventory_source, reason)
            raise RuntimeError(reason)

        # Shared Clan Castle and Siege interaction for both attack profiles.
        if profile.key in {"e_drag", "dragon"}:
            from vision.army.siege_popup_inventory_adapter import (
                select_edrag_siege_option,
            )
            from vision.clan_castle.clan_castle_interaction import (
                run_clan_castle_interaction,
            )

            siege_tap_min, siege_tap_max = timing_range_from_env(
                "BOBOT_SIEGE_TAP_DELAY", 0.6, 1.8
            )

            def pause_for_clan_castle(
                label: str,
                minimum: float,
                maximum: float,
            ) -> None:
                human_pause(
                    label,
                    min_seconds=minimum,
                    max_seconds=maximum,
                    log=lambda message: logging.info("%s", message),
                )

            def tap_clan_castle(x: int, y: int) -> None:
                logging.info(
                    "[SIEGE INTERACTION] Executing validated tap at (%d, %d).",
                    x,
                    y,
                )
                adb("shell", "input", "tap", str(x), str(y))

            interaction_result = run_clan_castle_interaction(
                inventory,
                original_screenshot=inventory_source,
                templates=templates,
                select_siege_option=select_edrag_siege_option,
                capture_screenshot=capture_screenshot,
                capture_screenshot_frame=capture_screenshot_frame,
                tap_callback=tap_clan_castle,
                pause_callback=pause_for_clan_castle,
                timing_range=(siege_tap_min, siege_tap_max),
                inventory_reader=read_army_bar,
            )

            inventory = interaction_result.inventory

            if interaction_result.performed:
                inventory_source = interaction_result.inventory_source
                logging.info(
                    "[CLAN CASTLE] Arrow detected=%s confidence=%.4f reason=%s",
                    interaction_result.arrow_result.detected,
                    interaction_result.arrow_result.confidence,
                    interaction_result.arrow_result.reason,
                )
                logging.info(
                    "[SIEGE POPUP] detected=%s classification_complete=%s "
                    "options=%d reason=%s",
                    interaction_result.selection_result.popup_detected,
                    interaction_result.selection_result.classification_complete,
                    len(interaction_result.selection_result.options),
                    interaction_result.selection_result.reason,
                )
                logging.info(
                    "[SIEGE VERIFY] Confirmed selected Siege Machine: %s",
                    interaction_result.selected_identity,
                )
                logging.info(
                    "[SIEGE VERIFY] accepted=%s slots=%d reason=%s",
                    interaction_result.inventory.accepted,
                    len(interaction_result.inventory.slots),
                    interaction_result.inventory.reason,
                )
            else:
                logging.info(
                    "[CLAN CASTLE] No interaction required: %s",
                    interaction_result.reason,
                )
        # Build the attack plan only from the final recognized inventory.
        plan = build_plan_from_inventory(
            inventory,
            profile,
            battlefield_verified=True,
            screenshot_fresh=True,
        )

        if not plan.accepted:
            reason = "Attack planning rejected safely: " + "; ".join(plan.errors)
            save_army_diagnostic(inventory_source, reason)
            raise RuntimeError(reason)

        logging.info(
            "[ATTACK PLAN] Accepted read-only plan with %d actions.",
            len(plan.actions),
        )
        for action in plan.actions:
            logging.info(
                "[ATTACK PLAN] step=%s slot=%s type=%s count=%s",
                action.step,
                action.slot_id,
                action.troop_type,
                action.count,
            )

        logging.info(
            "[ATTACK PLAN] Planning complete. The read-only plan is accepted; "
            "live deployment has not started."
        )

        # PRE-ATTACK BATTLEFIELD PREPARATION:
        # Four additional pinches, followed by exactly one downward swipe.
        # Any gesture failure stops the workflow before screenshot capture.
        logging.info("[PRE-ATTACK] Starting battlefield preparation")

        pre_zoom_min, pre_zoom_max = timing_range_from_env(
            "BOBOT_ZOOM_PAUSE", 1.0, 2.5
        )
        pre_attack_pause_kwargs = {
            "min_seconds": pre_zoom_min,
            "max_seconds": pre_zoom_max,
            "log": lambda message: logging.info("%s", message),
        }
        if cancel_check is not None:
            pre_attack_pause_kwargs["cancel_check"] = cancel_check
        human_pause(
            "before pre-attack zoom-out sequence",
            **pre_attack_pause_kwargs,
        )

        if cancel_check is not None and cancel_check():
            raise WorkflowCancelled(
                "Attack workflow cancelled before pre-attack gestures."
            )

        pre_attack_gesture_kwargs = {
            "zoom_gesture": send_centered_pinch_zoom_out,
            "adb_command": adb,
            "log": lambda message: logging.info("%s", message),
        }
        if cancel_check is not None:
            pre_attack_gesture_kwargs["cancel_check"] = cancel_check
        gesture_result = run_pre_attack_gestures(
            **pre_attack_gesture_kwargs
        )

        if cancel_check is not None and cancel_check():
            raise WorkflowCancelled(
                "Attack workflow cancelled after pre-attack gestures."
            )

        logging.info(
            "[PRE-ATTACK] Gestures complete: pinches=%d swipes=%d",
            gesture_result["zoom_gestures"],
            gesture_result["swipes"],
        )

        # Retain the post-gesture battlefield reference in RAM.
        # Production supplies the Central Screenshot Manager callback.
        if capture_screenshot_frame is not None:
            from vision.common.image_input import is_image_frame

            deployment_reference_frame = capture_screenshot_frame(
                "pre_attack_battlefield"
            )

            if (
                not is_image_frame(deployment_reference_frame)
                or deployment_reference_frame.size == 0
                or deployment_reference_frame.dtype.name != "uint8"
                or deployment_reference_frame.ndim != 3
                or deployment_reference_frame.shape[2] != 3
            ):
                raise RuntimeError(
                    "Post-gesture deployment reference frame is invalid."
                )

            logging.info(
                "[PRE-ATTACK] Deployment reference retained in RAM: "
                "shape=%s",
                deployment_reference_frame.shape,
            )
        else:
            # Legacy compatibility for callers without a manager callback.
            deployment_reference_screenshot = Path(
                capture_screenshot("pre_attack_battlefield")
            )

            if (
                not deployment_reference_screenshot.is_file()
                or deployment_reference_screenshot.stat().st_size == 0
            ):
                raise RuntimeError(
                    "Post-gesture deployment reference screenshot "
                    "is missing or empty."
                )

            logging.info(
                "[PRE-ATTACK] Legacy deployment reference saved: %s",
                deployment_reference_screenshot,
            )

        # Build the strategy schedule selected once for this accepted base.
        strategy_log_prefix = profile.key.upper()
        if profile.key == "e_drag":
            if attack_session.selected_strategy == "edrag_top_left":
                from attack.hv_attack.strategies.edrag.edrag_top_left import (
                    build_edrag_top_left_execution,
                )
                schedule_builder = build_edrag_top_left_execution
            elif attack_session.selected_strategy == "edrag_top_right":
                from attack.hv_attack.strategies.edrag.edrag_top_right import (
                    build_edrag_top_right_execution,
                )
                schedule_builder = build_edrag_top_right_execution
            else:
                raise RuntimeError(
                    "Accepted E-Drag session has no valid selected strategy."
                )

            seed_text = os.environ.get(
                "BOBOT_EDRAG_RANDOM_SEED",
                os.environ.get("BOBOT_TOP_LEFT_RANDOM_SEED", ""),
            ).strip()
            schedule_seed = int(seed_text) if seed_text else None
        elif profile.key == "dragon":
            if attack_session.selected_strategy == "dragon_top_left":
                from attack.hv_attack.strategies.dragon.dragon_top_left import (
                    build_dragon_top_left_execution,
                )
                schedule_builder = build_dragon_top_left_execution
            elif attack_session.selected_strategy == "dragon_top_right":
                from attack.hv_attack.strategies.dragon.dragon_top_right import (
                    build_dragon_top_right_execution,
                )
                schedule_builder = build_dragon_top_right_execution
            else:
                raise RuntimeError(
                    "Accepted Dragon session has no valid selected strategy."
                )

            seed_text = os.environ.get(
                "BOBOT_DRAGON_RANDOM_SEED",
                os.environ.get("BOBOT_TOP_LEFT_RANDOM_SEED", ""),
            ).strip()
            schedule_seed = int(seed_text) if seed_text else None
        else:
            raise RuntimeError(
                f"Unsupported attack profile for live strategy: {profile.key!r}"
            )

        # Army Bar card centers are taken from the recognized
        # inventory bounds. These coordinates are not mirrored by
        # the Top Right battlefield transformation.
        card_coordinates = {}

        for inventory_slot in inventory.slots:
            bounds = inventory_slot.card_bounds
            if bounds is None:
                continue

            if (
                not isinstance(bounds, (tuple, list))
                or len(bounds) != 4
                or any(type(value) is not int for value in bounds)
            ):
                raise RuntimeError(
                    f"Invalid card bounds for inventory slot "
                    f"'{inventory_slot.slot_id}'."
                )

            left, top, right, bottom = bounds
            if right <= left or bottom <= top:
                raise RuntimeError(
                    f"Empty or inverted card bounds for inventory slot "
                    f"'{inventory_slot.slot_id}'."
                )

            slot_id = inventory_slot.slot_id
            if not isinstance(slot_id, str) or not slot_id.strip():
                raise RuntimeError(
                    "Inventory contains a card with an invalid slot ID."
                )
            if slot_id in card_coordinates:
                raise RuntimeError(
                    f"Duplicate Army Bar card bounds for slot '{slot_id}'."
                )

            card_coordinates[slot_id] = (
                (left + right) // 2,
                (top + bottom) // 2,
            )

        selected_schedule = schedule_builder(
            plan,
            random_seed=schedule_seed,
            card_coordinates=card_coordinates,
        )
        if not selected_schedule.accepted:
            raise RuntimeError(
                f"{attack_session.selected_strategy} schedule rejected: "
                + "; ".join(selected_schedule.errors)
            )

        logging.info(
            "[%s EXECUTION] Strategy=%s events=%d seed=%s",
            strategy_log_prefix,
            attack_session.selected_strategy,
            len(selected_schedule.events),
            selected_schedule.random_seed,
        )
        for event in selected_schedule.events:
            logging.info(
                "[%s EXECUTION] seq=%d type=%s item=%s slot=%s "
                "count=%d coords=%s offset_seconds=%s note=%s",
                strategy_log_prefix,
                event.sequence, event.event_type, event.item,
                event.slot_id, event.count, event.coordinates,
                event.offset_seconds, event.note,
            )
        # Convert strategy events into the unified execution timeline.
        from attack.hv_attack.execution.card_selection import (
            build_card_selection_plan,
        )
        from attack.hv_attack.execution.event_scheduler import (
            schedule_events,
        )
        from attack.hv_attack.execution.live_executor import (
            run_live_deployment,
        )

        event_schedule = schedule_events(
            selected_schedule.events,
            random_seed=selected_schedule.random_seed,
        )
        if not event_schedule.accepted:
            raise RuntimeError(
                "Event scheduler rejected the attack: "
                + "; ".join(event_schedule.errors)
            )

        # TEMPORARY DIAGNOSTIC: inspect actual event intervals.
        logging.info(
            "\n[%s TIMELINE AUDIT] "
            "Comparing scheduled intervals with actual tap intervals",
            strategy_log_prefix,
        )

        selection_event_types = {
            "troop_deploy",
            "spell_deploy",
            "clan_castle_spell_deploy",
            "remaining_deploy",
        }

        invalidating_event_types = {
            "hero_deploy",
            "siege_deploy",
            "hero_ability",
        }

        def _audit_interval(event):
            if not event.taps:
                return None
            return (
                event.taps[0].at_seconds,
                event.taps[-1].at_seconds,
            )

        for target in event_schedule.events:
            if target.event_type not in selection_event_types:
                continue

            target_actual = _audit_interval(target)

            logging.info(
                "[TARGET] seq=%s type=%s item=%s slot=%s "
                "base=(%.3f, %.3f) actual=%s",
                target.event_sequence,
                target.event_type,
                target.item,
                target.slot_id,
                target.start_at_seconds,
                target.completed_at_seconds,
                (
                    f"({target_actual[0]:.3f}, {target_actual[1]:.3f})"
                    if target_actual else "no taps"
                ),
            )

            for other in event_schedule.events:
                if other.event_type not in invalidating_event_types:
                    continue

                other_actual = _audit_interval(other)
                if target_actual is None or other_actual is None:
                    continue

                base_overlap = (
                    other.start_at_seconds <= target.completed_at_seconds
                    and target.start_at_seconds <= other.completed_at_seconds
                )

                actual_overlap = (
                    other_actual[0] <= target_actual[1]
                    and target_actual[0] <= other_actual[1]
                )

                if base_overlap or actual_overlap:
                    logging.info(
                        "[OVERLAP] target_seq=%s target=%s/%s "
                        "invalidator_seq=%s invalidator=%s/%s "
                        "invalidator_base=(%.3f, %.3f) "
                        "invalidator_actual=(%.3f, %.3f) "
                        "base_overlap=%s actual_overlap=%s",
                        target.event_sequence,
                        target.event_type,
                        target.item,
                        other.event_sequence,
                        other.event_type,
                        other.item,
                        other.start_at_seconds,
                        other.completed_at_seconds,
                        other_actual[0],
                        other_actual[1],
                        base_overlap,
                        actual_overlap,
                    )

        # END TEMPORARY DIAGNOSTIC
        selection_plan = build_card_selection_plan(
            event_schedule,
            card_coordinates,
        )
        if not selection_plan.accepted:
            raise RuntimeError(
                "Card selection planner rejected the attack: "
                + "; ".join(selection_plan.errors)
            )

        logging.info(
            "[%s EXECUTION] Unified timeline: events=%d taps=%d",
            strategy_log_prefix,
            len(event_schedule.events),
            len(event_schedule.taps),
        )
        logging.info(
            "[%s EXECUTION] Card selections: pre_attack=%s "
            "timeline=%d unavailable=%d",
            strategy_log_prefix,
            selection_plan.pre_attack_selection is not None,
            len(selection_plan.selections),
            len(selection_plan.unavailable),
        )

        for unavailable in selection_plan.unavailable:
            logging.warning(
                "[%s EXECUTION] Selection unavailable: "
                "slot=%s target_sequence=%s reason=%s",
                strategy_log_prefix,
                unavailable.slot_id,
                unavailable.target_event_sequence,
                unavailable.reason,
            )

        def live_adb_tap(x, y):
            adb(
                "shell",
                "input",
                "tap",
                str(x),
                str(y),
                timeout=5,
            )

        live_result = run_live_deployment(
            enabled=(
                os.environ.get("BOBOT_ENABLE_LIVE_DEPLOYMENT") == "1"
            ),
            schedule=event_schedule,
            selection_plan=selection_plan,
            card_coordinates=card_coordinates,
            adb_tap=live_adb_tap,
            log=lambda message: logging.info("%s", message),
            cancel_check=cancel_check,
            **(
                {"progress_callback": progress_callback}
                if progress_callback is not None
                else {}
            ),
            **({"handle_popup": handle_popup} if handle_popup is not None else {}),
        )

        if live_result is not None:
            logging.info(
                "[LIVE DEPLOYMENT] Result: accepted=%s completed=%s "
                "stopped=%s taps=%d indeterminate=%s error=%s",
                live_result.accepted,
                live_result.completed,
                live_result.stopped,
                live_result.executed_taps,
                live_result.indeterminate,
                live_result.error,
            )

    else:
        logging.info(
            "[SCOUT] No qualifying target found within the configured limit."
        )

    return {
        "matchmaking_mode": matchmaking_mode,
        "scout_result": scout_result,
        "live_result": live_result,
        "live_adb_tap": live_adb_tap,
    }
