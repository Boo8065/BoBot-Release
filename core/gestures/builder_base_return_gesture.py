
import time

from core.runtime.human_timing import human_pause, timing_range_from_env
from core.runtime.lifecycle import WorkflowCancelled


PAN_START = (800, 80)
PAN_END = (800, 380)
PAN_DISTANCE_PX = PAN_END[1] - PAN_START[1]
PAN_DURATION_MS = 1000


def run_builder_base_return_gestures(
    *,
    zoom_out_gesture,
    adb_command,
    before_pan=None,
    sleep=None,
    log=None,
    cancel_check=None,
    settle_seconds=None,
):
    """Zoom before Clock Tower handling and again before panning down 300 pixels."""

    def check_cancelled():
        if cancel_check is None:
            return

        try:
            cancelled = cancel_check()
        except Exception as exc:
            raise WorkflowCancelled(
                "Builder Base return navigation cancellation "
                f"check failed safely: {exc}"
            ) from exc

        if cancelled:
            raise WorkflowCancelled(
                "Builder Base return navigation cancelled."
            )

    sleep_fn = sleep or time.sleep

    check_cancelled()

    if log:
        log("[BB RETURN NAV] Sending one zoom-out pinch")

    zoom_result = zoom_out_gesture()
    if zoom_result is False or zoom_result is None:
        raise RuntimeError("Builder Base zoom-out was not confirmed")

    check_cancelled()

    if settle_seconds is not None:
        # Explicit override retained for tests and legacy callers.
        if settle_seconds:
            sleep_fn(settle_seconds)
    else:
        pause_min, pause_max = timing_range_from_env(
            "BOBOT_BB_RETURN_DELAY", 1.0, 2.0
        )
        human_pause(
            "before Builder Base return pan",
            min_seconds=pause_min,
            max_seconds=pause_max,
            log=log or (lambda _message: None),
            sleep=sleep_fn,
            cancel_check=check_cancelled,
        )

    check_cancelled()

    if before_pan is not None:
        if log:
            log("[BB RETURN NAV] Running pre-pan Builder Base action")
        before_pan()
        check_cancelled()

    # Clock Tower activation can move the map. Reapply zoom-out after that
    # optional action (or after its safe skip) so the boat reveal pan starts
    # from a consistent camera state.
    if log:
        log("[BB RETURN NAV] Sending safety zoom-out pinch before return pan")

    zoom_result = zoom_out_gesture()
    if zoom_result is False or zoom_result is None:
        raise RuntimeError(
            "Builder Base pre-pan safety zoom-out was not confirmed"
        )

    check_cancelled()

    if settle_seconds is not None:
        if settle_seconds:
            sleep_fn(settle_seconds)
    else:
        human_pause(
            "after Builder Base pre-pan zoom",
            min_seconds=0.5,
            max_seconds=1.0,
            log=log or (lambda _message: None),
            sleep=sleep_fn,
            cancel_check=check_cancelled,
        )

    check_cancelled()

    if log:
        log(
            "[BB RETURN NAV] Panning down 300 px "
            "(one 300 px downward drag) to reveal the boat"
        )

    swipe_result = adb_command(
        "shell",
        "input",
        "swipe",
        str(PAN_START[0]),
        str(PAN_START[1]),
        str(PAN_END[0]),
        str(PAN_END[1]),
        str(PAN_DURATION_MS),
        timeout=5,
    )

    if swipe_result is False or swipe_result is None:
        raise RuntimeError(
            "Builder Base downward pan was not confirmed"
        )

    check_cancelled()

    return {
        "zoom_gestures": 2,
        "pans": 1,
        "pan_start": PAN_START,
        "pan_end": PAN_END,
        "pan_distance_px": PAN_DISTANCE_PX,
        "pan_duration_ms": PAN_DURATION_MS,
    }

