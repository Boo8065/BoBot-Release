import time

from core.runtime.lifecycle import WorkflowCancelled

PRE_ATTACK_ZOOM_GESTURES = 2

SWIPE_START = (800, 80)
SWIPE_END = (800, 750)
SWIPE_DURATION_MS = 500


def run_pre_attack_gestures(
    zoom_gesture,
    adb_command,
    sleep=None,
    log=None,
    cancel_check=None,
):
    """Perform two pre-attack pinches followed by one downward swipe."""
    def check_cancelled():
        if cancel_check is not None and cancel_check():
            raise WorkflowCancelled(
                "Pre-attack battlefield preparation cancelled."
            )

    sleep_fn = sleep or time.sleep

    check_cancelled()
    for index in range(1, PRE_ATTACK_ZOOM_GESTURES + 1):
        check_cancelled()
        if log:
            log(
                f"[PRE-ATTACK ZOOM] Pinch gesture "
                f"{index}/{PRE_ATTACK_ZOOM_GESTURES}"
            )

        zoom_gesture()
        check_cancelled()

        if index < PRE_ATTACK_ZOOM_GESTURES:
            sleep_fn(0.2)
            check_cancelled()

    check_cancelled()
    if log:
        log("[PRE-ATTACK SWIPE] Sending one downward swipe")

    adb_command(
        "shell",
        "input",
        "swipe",
        str(SWIPE_START[0]),
        str(SWIPE_START[1]),
        str(SWIPE_END[0]),
        str(SWIPE_END[1]),
        str(SWIPE_DURATION_MS),
        timeout=5,
    )

    return {
        "zoom_gestures": PRE_ATTACK_ZOOM_GESTURES,
        "swipes": 1,
        "swipe_start": SWIPE_START,
        "swipe_end": SWIPE_END,
        "swipe_duration_ms": SWIPE_DURATION_MS,
    }
