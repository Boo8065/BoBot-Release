from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image

# Reference screenshot resolution: 1600x900.
# Crop uses Python slicing: x=18..193, y=714..891 (176x178 pixels).
ATTACK_BUTTON_ROI = (18, 714, 194, 892)
DEFAULT_THRESHOLD = 0.80


@dataclass(frozen=True)
class DetectionResult:
    state: str
    matched_template: str | None
    score: float
    scores: dict[str, float]
    reason: str


def _load_templates(template_dir: Path) -> dict[str, np.ndarray]:
    templates: dict[str, np.ndarray] = {}
    for path in sorted(template_dir.glob("Attack_Button_*.png")):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unable to read template: {path}")
        if image.shape[1] != 176 or image.shape[0] != 178:
            raise ValueError(
                f"Unexpected template size for {path.name}: "
                f"{image.shape[1]}x{image.shape[0]} (expected 176x178)"
            )
        templates[path.name] = image

    if not templates:
        raise FileNotFoundError(f"No Attack_Button_*.png templates in {template_dir}")
    return templates


def detect_attack_button(
    screenshot_path: object,
    template_dir: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> DetectionResult:
    """
    Identify one of the supplied Battle-button reference images.

    This is only a Home Village candidate signal, not conclusive proof of
    Home Village. Callers must cross-check additional UI evidence.
    """
    if template_dir is None:
        template_dir = Path(__file__).resolve().parents[2] / "assets" / "attack_button"
    template_dir = Path(template_dir)

    screen = load_image(screenshot_path, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Unable to read screenshot: {screenshot_path}")

    height, width = screen.shape[:2]
    left, top, right, bottom = ATTACK_BUTTON_ROI
    if width != 1600 or height != 900:
        return DetectionResult(
            state="UNKNOWN",
            matched_template=None,
            score=0.0,
            scores={},
            reason=f"Unexpected screenshot size {width}x{height}; expected 1600x900",
        )

    roi = screen[top:bottom, left:right]
    templates = _load_templates(template_dir)
    scores: dict[str, float] = {}

    for name, template in templates.items():
        match = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        scores[name] = float(match[0, 0])

    best_name = max(scores, key=scores.get)
    best_score = scores[best_name]

    if best_score >= threshold:
        return DetectionResult(
            state="HOME_VILLAGE_CANDIDATE",
            matched_template=best_name,
            score=best_score,
            scores=scores,
            reason=(
                "Battle button matched a supplied reference; "
                "additional UI checks required"
            ),
        )

    return DetectionResult(
        state="UNKNOWN",
        matched_template=best_name,
        score=best_score,
        scores=scores,
        reason=f"Best score {best_score:.3f} is below threshold {threshold:.3f}",
    )

