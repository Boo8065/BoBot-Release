"""Read the Build panel without selecting or starting any upgrades."""

import logging
import time
from pathlib import Path

import numpy as np

from core.runtime.lifecycle import ScreenRecoveryRequired, WorkflowCancelled
from vision.home_village.attack_flow_detection import detect_button_template
from vision.home_village.upgrade_panel import (
    TIME_UNKNOWN,
    read_counter,
    read_upgrade,
)
from workflows.builder_base.builder_base_navigation import detect_home_village_combined

_CONTROLS = {
    "build": (1405, 715, 1583, 892),
    "close": (1548, 0, 1600, 58),
    "workers": (1172, 805, 1275, 850),
    "research": (1280, 805, 1375, 850),
    "pet": (1495, 805, 1599, 850),
}
_TAB_X = {"workers": 1190, "research": 1300, "pet": 1520}
# The same reading must show on two screens before it is reported.
_UPGRADE_READS = 3


def check_village_status(
    *, project_dir, capture, tap, cancelled, sleep=time.sleep, save_problem_screen=None,
):
    """Return the workers, research, and pet readings. Unclear ones are "Unknown".

    ``save_problem_screen`` receives the frame and the tab of an unclear upgrade.
    """
    assets = Path(project_dir) / "assets" / "village_status"
    result = dict.fromkeys(_TAB_X, "Unknown")

    def ensure_running():
        if cancelled():
            raise WorkflowCancelled("Village status check cancelled.")

    def control(frame, name):
        match = detect_button_template(frame, assets / f"{name}.png", 0.84, roi=_CONTROLS[name])
        return match.center if match.found else None

    def wait(label, detect):
        matches = 0
        for _ in range(5):
            ensure_running()
            frame = capture(label)
            matches = matches + 1 if detect(frame) else 0
            if matches == 2:
                return frame
            sleep(0.35)
        return None

    def selected(frame, tab):
        x = _TAB_X[tab]
        return control(frame, "close") and np.median(frame[877:895, x:x + 20, 0]) > 105

    def upgrade(frame, tab):
        seen = []
        for attempt in range(_UPGRADE_READS):
            if attempt:
                ensure_running()
                sleep(0.35)
                frame = capture(f"village_status_{tab}")
            if not selected(frame, tab):
                break
            try:
                value = read_upgrade(frame, tab)
            except (RuntimeError, TimeoutError) as exc:
                logging.warning("[VILLAGE STATUS] %s OCR failed: %s", tab, exc)
                value = None
            if value is not None and value in seen:
                if TIME_UNKNOWN in value:
                    save_problem(frame, tab)
                return value
            seen.append(value)
        logging.info("[VILLAGE STATUS] %s not clear. Readings: %s", tab, seen)
        save_problem(frame, tab)
        return "Unknown"

    def save_problem(frame, tab):
        if save_problem_screen is None:
            return
        try:
            save_problem_screen(frame, tab)
        except Exception as exc:
            logging.warning("[VILLAGE STATUS] Could not save the screen: %s", exc)

    frame = capture("village_status_home")
    if detect_home_village_combined(frame).state != "HOME_VILLAGE_CANDIDATE":
        return result
    build = control(frame, "build")
    if build is None:
        return result
    ensure_running()
    tap(*build)
    try:
        frame = wait("village_status_panel", lambda frame: control(frame, "close"))
        for tab in _TAB_X:
            if frame is None:
                break
            if not selected(frame, tab):
                point = control(frame, tab)
                if point is None:
                    continue
                ensure_running()
                tap(*point)
                frame = wait(f"village_status_{tab}", lambda frame: selected(frame, tab))
                if frame is None:
                    break
            if tab == "workers":
                counter = read_counter(frame, tab)
                if counter is not None:
                    result[tab] = "{}/{}".format(*counter)
            else:
                result[tab] = upgrade(frame, tab)
    finally:
        ensure_running()
        frame = capture("village_status_close")
        close = control(frame, "close")
        if close is not None:
            tap(*close)
        if wait(
            "village_status_return",
            lambda frame: detect_home_village_combined(frame).state == "HOME_VILLAGE_CANDIDATE",
        ) is None:
            raise ScreenRecoveryRequired("Village status check could not verify return to Home Village.")
    return result
