"""Match the normal-speed control on an active Builder Base battle frame."""

from pathlib import Path

from vision.common.image_input import load_image
from vision.home_village.attack_flow_detection import (
    ButtonMatch,
    detect_button_template,
)

SPEED_UP_ROI = (1484, 459, 1588, 569)
BATTLE_TIMER_ROI = (701, 10, 899, 47)


def detect_builder_base_speed_up(
    screenshot: object, *, project_dir: str | Path,
) -> ButtonMatch | None:
    """Require the green 1x label and the active battle timer heading."""
    frame = load_image(screenshot)
    if frame is None or frame.shape[:2] != (900, 1600):
        return None

    templates = Path(project_dir) / "assets" / "builder_base" / "Attack"
    speed_up = templates / "bb_speed_up_1x.png"
    timer = templates / "bb_battle_ends_in.png"
    if not speed_up.is_file() or not timer.is_file():
        return None

    button = detect_button_template(frame, speed_up, 0.95, roi=SPEED_UP_ROI)
    if button.found and detect_button_template(frame, timer, 0.90, roi=BATTLE_TIMER_ROI).found:
        return button
    return None
