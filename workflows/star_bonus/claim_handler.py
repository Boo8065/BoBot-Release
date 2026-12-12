from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vision.home_village.attack_flow_detection import detect_button_template
from vision.home_village.star_bonus_detection import detect_star_bonus_screen

CLAIM_TEMPLATE = "star_bonus_claim_button.png"


def _wait_for_ui_transition(sleep, emit, label):
    delay = random.uniform(6.0, 10.0)
    emit(
        f"[UI SETTLE] {label}: waiting {delay:.2f} seconds "
        "(randomized 6-10 seconds)."
    )
    sleep(delay)


def _validate_screenshot(source, description: str):
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise RuntimeError(f"{description}: screenshot frame is empty.")
        if source.dtype != np.uint8:
            raise RuntimeError(f"{description}: screenshot frame must use uint8.")
        if source.ndim not in (2, 3):
            raise RuntimeError(f"{description}: invalid screenshot dimensions.")
        if source.ndim == 3 and source.shape[2] not in (3, 4):
            raise RuntimeError(f"{description}: invalid screenshot channels.")
        return source

    path = Path(source)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(
            f"{description}: screenshot missing or empty: {path}"
        )
    return path


@dataclass(frozen=True)
class ClaimHandlerResult:
    success: bool
    taps_completed: int
    resulting_state: str
    screenshot_path: str | None
    reason: str
    screenshot_frame: np.ndarray | None = None


def claim_star_bonus_reward(
    *,
    project_dir: str | Path,
    screenshot_path: str | Path | np.ndarray,
    tap: Callable[[int, int], Any],
    capture_screenshot: Callable[[str], str | Path] | None = None,
    verify_home_village: Callable[[], Any],
    sleep: Callable[[float], None],
    capture_screenshot_frame: Callable[[str], np.ndarray] | None = None,
    log: Callable[[str], None] | None = None,
    threshold: float = 0.80,
) -> ClaimHandlerResult:
    """Claim a positively identified Star Bonus reward exactly once."""

    emit = log or (lambda _message: None)
    project_dir = Path(project_dir)

    initial_screenshot = _validate_screenshot(
        screenshot_path,
        "Claim refused",
    )

    reward = detect_star_bonus_screen(
        initial_screenshot,
        project_dir,
        home_village_verified=False,
        threshold=threshold,
    )

    if reward.state != "REWARD_SCREEN":
        raise RuntimeError(
            "Claim refused: reward screen was not positively identified. "
            f"Detected {reward.state}: {reward.reason}"
        )

    claim_template = project_dir / "assets" / "star_bonus" / CLAIM_TEMPLATE

    if not claim_template.is_file():
        raise FileNotFoundError(
            f"Star Bonus Claim template missing: {claim_template}"
        )

    claim_match = detect_button_template(
        initial_screenshot,
        claim_template,
        threshold,
    )

    if not claim_match.found:
        raise RuntimeError(
            "Claim refused: Claim button was not positively identified. "
            f"Matcher reason: {claim_match.reason}"
        )

    if claim_match.center is None:
        raise RuntimeError(
            "Claim refused: detected Claim button has no usable tap coordinate."
        )

    x, y = claim_match.center

    emit(
        f"[STAR BONUS] Reward screen and Claim button verified "
        f"at ({x}, {y})."
    )

    # Claim is deliberately tapped only once.
    tap(x, y)
    emit("[STAR BONUS] Claim tap dispatched once.")

    _wait_for_ui_transition(sleep, emit, "Star Bonus Claim Reward")

    if capture_screenshot_frame is not None:
        result_screenshot = _validate_screenshot(
            capture_screenshot_frame("star_bonus_claim_result"),
            "Claim tap was dispatched, but the post-claim RAM screenshot is invalid",
        )
        result_frame = result_screenshot
        result_path = None
    elif capture_screenshot is not None:
        result_screenshot = _validate_screenshot(
            capture_screenshot("star_bonus_claim_result"),
            "Claim tap was dispatched, but the post-claim screenshot is invalid",
        )
        result_frame = None
        result_path = str(result_screenshot)
    else:
        raise RuntimeError(
            "Claim tap was dispatched, but no screenshot capture callback "
            "is configured."
        )

    # Claim Reward is expected to reveal the second chest.
    # Do not attempt Home Village verification at this stage.
    next_screen = detect_star_bonus_screen(
        result_screenshot,
        project_dir,
        home_village_verified=False,
        threshold=threshold,
    )

    if next_screen.state != "SECOND_CHEST":
        raise RuntimeError(
            "Claim tap was dispatched, but the expected second chest "
            "was not positively identified. "
            f"Detected {next_screen.state}: {next_screen.reason}"
        )

    if next_screen.center is None:
        raise RuntimeError(
            "Second chest was detected without a usable tap coordinate."
        )

    emit(
        "[STAR BONUS] Second chest positively identified after Claim "
        f"at {next_screen.center}."
    )

    return ClaimHandlerResult(
        success=True,
        taps_completed=1,
        resulting_state="SECOND_CHEST",
        screenshot_path=result_path,
        screenshot_frame=result_frame,
        reason="Claim tapped once; second chest positively identified.",
    )
