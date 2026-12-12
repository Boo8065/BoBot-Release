"""Clan Capital icon and Forge control detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from vision.common.image_input import load_image


CLAN_CAPITAL_ICON_RELATIVE_PATH = Path("assets") / "resources" / "clan_capital_icon.png"
CLAN_CAPITAL_ICON_ROI = (0, 480, 1200, 900)
CLAN_CAPITAL_ICON_THRESHOLD = 0.74
CLAN_CAPITAL_ICON_SCALES = (0.80, 0.90, 1.00, 1.10, 1.20)


@dataclass(frozen=True)
class ClanCapitalIconDetection:
    found: bool
    score: float
    location: tuple[int, int] | None
    reason: str


def detect_clan_capital_icon(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = CLAN_CAPITAL_ICON_THRESHOLD,
) -> ClanCapitalIconDetection:
    """Find the Clan Capital map icon in the lower Home Village screen."""
    root = Path(project_dir) if project_dir is not None else Path(__file__).resolve().parents[2]
    template_path = root / CLAN_CAPITAL_ICON_RELATIVE_PATH
    screen = load_image(screenshot, cv2.IMREAD_GRAYSCALE)
    template = load_image(template_path, cv2.IMREAD_GRAYSCALE)
    if screen is None:
        return ClanCapitalIconDetection(False, 0.0, None, "Screenshot could not be loaded")
    if template is None:
        return ClanCapitalIconDetection(False, 0.0, None, f"Missing icon template: {template_path}")
    height, width = screen.shape[:2]
    if (width, height) != (1600, 900):
        return ClanCapitalIconDetection(
            False, 0.0, None, f"Unexpected screenshot size {width}x{height}; expected 1600x900"
        )

    left, top, right, bottom = CLAN_CAPITAL_ICON_ROI
    search = screen[top:bottom, left:right]
    best_score = -1.0
    best_center = None
    for scale in CLAN_CAPITAL_ICON_SCALES:
        scaled_width = max(1, round(template.shape[1] * scale))
        scaled_height = max(1, round(template.shape[0] * scale))
        if scaled_width > search.shape[1] or scaled_height > search.shape[0]:
            continue
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        scaled = cv2.resize(template, (scaled_width, scaled_height), interpolation=interpolation)
        match = cv2.matchTemplate(search, scaled, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(match)
        if score > best_score:
            best_score = float(score)
            best_center = (
                left + int(location[0]) + scaled_width // 2,
                top + int(location[1]) + scaled_height // 2,
            )

    if best_center is None:
        return ClanCapitalIconDetection(False, 0.0, None, "No valid template match could be computed")
    if best_score < threshold:
        return ClanCapitalIconDetection(
            False, best_score, None,
            f"Best icon score {best_score:.3f} below threshold {threshold:.3f}",
        )
    return ClanCapitalIconDetection(
        True, best_score, best_center,
        f"Clan Capital icon matched at {best_center} ({best_score:.3f})",
    )
