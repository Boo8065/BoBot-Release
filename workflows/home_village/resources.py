from dataclasses import dataclass
from datetime import datetime

import cv2

from core.runtime.lifecycle import WorkflowCancelled


@dataclass(frozen=True)
class ResourceWorkflowResult:
    """Structured outcomes from collection and post-collection diagnostics."""

    collection_status: str
    collection_result: object
    player_hud: object | None
    hud_read_success: bool
    profile_saved: bool
    hud_error: str | None = None
    profile_error: str | None = None


def run_resource_workflow(
    *,
    adb_path,
    device,
    screenshots,
    project,
    adb,
    capture_screenshot,
    validate_live_resources,
    ResourceDetectionResult,
    build_one_per_resource_plan,
    CollectionExecutionResult,
    execute_one_per_resource,
    read_player_resource_hud,
    save_player_resource_snapshot,
    logger,
    cancel_check=None,
    capture_screenshot_frame=None,
):
    """Run live resource validation, collection, and player HUD stages."""

    def check_cancelled():
        if cancel_check is not None and cancel_check():
            raise WorkflowCancelled("Resource workflow cancelled")

    check_cancelled()

    # ACTION CONTRACT:
    # Timeout: at most 10 seconds for the entire resource-validation stage.
    # Expected result: fresh screenshot, resource counts, and annotated preview.
    # Recovery: if validation fails, stop without tapping or continuing.
    check_cancelled()
    resource_result = validate_live_resources(
        str(adb_path),
        device,
        screenshots,
        home_village_verified=True,
        timeout_seconds=10,
        **(
            {
                "capture_frame_fn": (
                    lambda timeout: capture_screenshot_frame(
                        "resource_validation", timeout_seconds=timeout
                    )
                )
            }
            if capture_screenshot_frame is not None
            else {}
        ),
    )
    check_cancelled()

    logger.info(
        "[RESOURCE VALIDATION] detected=%s selected=%s elapsed=%.2fs",
        resource_result.detected_counts,
        resource_result.selected_counts,
        resource_result.elapsed_seconds,
    )

    if resource_result.screenshot_path:
        logger.info(
            "[RESOURCE VALIDATION] Screenshot: %s",
            resource_result.screenshot_path,
        )
    if resource_result.preview_path:
        logger.info(
            "[RESOURCE VALIDATION] Preview: %s",
            resource_result.preview_path,
        )

    if not resource_result.success:
        logger.error(
            "[STOP] Read-only resource validation failed: %s",
            resource_result.reason,
        )
        raise RuntimeError(
            "Read-only resource validation failed: " + resource_result.reason
        )

    # COLLECTION STAGE:
    # Reuse targets from the existing detection pass; never re-detect here.
    detection_for_collection = ResourceDetectionResult(
        targets=tuple(resource_result.targets),
        counts=dict(resource_result.detected_counts),
        notes=("Reused targets from live resource validation",),
    )
    check_cancelled()
    collection_plan = build_one_per_resource_plan(detection_for_collection)
    check_cancelled()

    resources = ("gold", "elixir", "dark_elixir")
    no_targets = not resource_result.targets and all(
        int(resource_result.detected_counts.get(resource, 0) or 0) == 0
        for resource in resources
    )

    if no_targets:
        logger.info("[COLLECTION] No resource icons detected; skipping collection and reading HUD.")
        collection_result = CollectionExecutionResult(
            accepted=False, completed=False, executed_taps=0, tapped_resources=(), error="",
        )
    elif collection_plan.accepted:
        planned_resources = {target.resource for target in collection_plan.targets}
        for resource in resources:
            if resource not in planned_resources:
                logger.info("[COLLECTION] %s icon not detected; skipping this resource.", resource.upper())
        try:
            preview_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            collection_preview = (
                screenshots / f"collection_preview_{preview_stamp}.png"
            )
            if getattr(resource_result, "preview_frame", None) is not None:
                collection_image = resource_result.preview_frame.copy()
                save_collection_preview = False
            elif resource_result.screenshot_path:
                collection_image = cv2.imread(
                    resource_result.screenshot_path,
                    cv2.IMREAD_COLOR,
                )
                save_collection_preview = True
            else:
                collection_image = None
                save_collection_preview = False
            if collection_image is None:
                raise RuntimeError(
                    "Could not access the in-memory or saved resource validation image."
                )

            collection_colors = {
                "gold": (0, 215, 255),
                "elixir": (255, 0, 255),
                "dark_elixir": (255, 100, 0),
            }
            logger.info(
                "[COLLECTION] Review %d detected current-frame target(s):",
                len(collection_plan.targets),
            )
            for number, target in enumerate(collection_plan.targets, start=1):
                x, y = target.tap_point
                color = collection_colors[target.resource]
                cv2.rectangle(
                    collection_image,
                    (target.x, target.y),
                    (target.x + target.width, target.y + target.height),
                    color,
                    3,
                )
                cv2.circle(collection_image, (x, y), 8, color, -1)
                cv2.circle(collection_image, (x, y), 12, (255, 255, 255), 2)
                label = (
                    f"{number} {target.resource.upper()} "
                    f"({x},{y}) score={target.score:.3f}"
                )
                cv2.putText(
                    collection_image,
                    label,
                    (target.x, max(22, target.y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                logger.info(
                    "[COLLECTION] %d. %s tap=(%d,%d) score=%.4f",
                    number, target.resource.upper(), x, y, target.score,
                )

            if save_collection_preview:
                if not cv2.imwrite(str(collection_preview), collection_image):
                    raise RuntimeError("Could not save collection preview.")
                logger.info("[COLLECTION] Preview: %s", collection_preview)
            else:
                logger.info(
                    "[COLLECTION] Annotated preview retained in RAM; "
                    "no routine screenshot file written."
                )
            logger.info(
                "[COLLECTION] Automatic collection enabled. "
                "Proceeding with %d planned tap(s).",
                len(collection_plan.targets),
            )

            def collection_adb_tap(x, y):
                logger.info(
                    "[COLLECTION] Sending one ADB tap at (%d,%d)", x, y
                )
                adb("shell", "input", "tap", str(x), str(y), timeout=5)

            collection_result = execute_one_per_resource(
                collection_plan,
                tap=collection_adb_tap,
                log=lambda message: logger.info("%s", message),
                cancel_check=cancel_check,
            )
        except WorkflowCancelled:
            raise
        except Exception as exc:
            # Do not let collection preparation failure suppress the HUD stage.
            collection_result = CollectionExecutionResult(
                accepted=True,
                completed=False,
                executed_taps=0,
                tapped_resources=(),
                error=f"{type(exc).__name__}: {exc}",
            )
            logger.exception("[COLLECTION] Collection stage failed.")
    else:
        for error in collection_plan.errors:
            logger.error("[COLLECTION] Plan rejected: %s", error)
        collection_result = CollectionExecutionResult(
            accepted=False,
            completed=False,
            executed_taps=0,
            tapped_resources=(),
            error="; ".join(collection_plan.errors),
        )

    logger.info(
        "[COLLECTION] Result: accepted=%s completed=%s taps=%d "
        "resources=%s error=%s",
        collection_result.accepted,
        collection_result.completed,
        collection_result.executed_taps,
        collection_result.tapped_resources,
        collection_result.error,
    )
    if collection_result.completed:
        logger.info(
            "[COLLECTION] Completed %d tap(s): %s",
            collection_result.executed_taps,
            collection_result.tapped_resources,
        )
    elif not collection_result.accepted and not no_targets:
        logger.warning("[COLLECTION] Collection rejected; proceeding to HUD read.")
    elif collection_result.accepted:
        logger.warning("[COLLECTION] Collection incomplete; proceeding to HUD read.")

    # Classify collection independently from the diagnostic HUD stage.
    if no_targets:
        collection_status = "NO_TARGETS"
    elif collection_result.accepted and collection_result.completed:
        collection_status = "COMPLETED"
    elif not collection_result.accepted:
        collection_status = "FAILED"
    else:
        collection_status = "INCOMPLETE"

    logger.info("[COLLECTION] Workflow status: %s", collection_status)
    check_cancelled()

    # POST-COLLECTION PLAYER HUD:
    # Exactly one fresh screenshot; informational only, no repeat collection.
    # HUD failures must never prevent the established Attack Flow.
    player_hud = None
    hud_read_success = False
    profile_saved = False
    hud_error = None
    profile_error = None

    try:
        check_cancelled()
        if capture_screenshot_frame is not None:
            post_collection_screenshot = capture_screenshot_frame(
                "post_collection_hud"
            )
        else:
            post_collection_screenshot = capture_screenshot("post_collection_hud")
        check_cancelled()
        player_hud = read_player_resource_hud(post_collection_screenshot)
        check_cancelled()
        logger.info("[PLAYER HUD] Screenshot: %s", player_hud.screenshot_path)
        for resource in ("gold", "elixir", "dark_elixir"):
            reading = player_hud.resources[resource]
            amount_text = (
                f"{reading.amount:,}" if reading.amount is not None else "UNREADABLE"
            )
            fill_text = (
                f"{reading.bar.fill_ratio:.4f}"
                if reading.bar.fill_ratio is not None else "UNKNOWN"
            )
            logger.info(
                "[PLAYER HUD] %s amount=%s bar_fill=%s "
                "bar_status=%s bar_confidence=%.4f",
                resource.upper(),
                amount_text,
                fill_text,
                reading.bar.status,
                reading.bar.confidence,
            )

        hud_read_success = True

        # Save the HUD snapshot independently. Persistence failure is diagnostic.
        try:
            profile_file = save_player_resource_snapshot(
                player_hud,
                profiles_root=project / "profiles",
                account_id="account_1",
            )
            profile_saved = True
            logger.info("[PLAYER PROFILE] Snapshot saved: %s", profile_file)
        except WorkflowCancelled:
            raise
        except Exception as exc:
            profile_error = f"{type(exc).__name__}: {exc}"
            logger.exception(
                "[PLAYER PROFILE] Snapshot save failed; "
                "continuing to Attack Flow."
            )

    except WorkflowCancelled:
        raise
    except Exception as exc:
        hud_error = f"{type(exc).__name__}: {exc}"
        logger.exception(
            "[PLAYER HUD] Post-collection screenshot/read failed; "
            "continuing to Attack Flow."
        )

    return ResourceWorkflowResult(
        collection_status=collection_status,
        collection_result=collection_result,
        player_hud=player_hud,
        hud_read_success=hud_read_success,
        profile_saved=profile_saved,
        hud_error=hud_error,
        profile_error=profile_error,
    )
