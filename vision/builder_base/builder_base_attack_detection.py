from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from vision.common.image_input import load_image


SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 900

ATTACK_ICON_ROI = (0, 680, 220, 900)
ATTACK_ICON_THRESHOLD = 0.85

FIND_NOW_THRESHOLD = 0.90

END_BATTLE_ROI = (0, 560, 450, 700)
END_BATTLE_THRESHOLD = 0.88


@dataclass(frozen=True)
class BuilderBaseAttackDetection:
    state: str
    score: float
    location: tuple[int, int] | None
    tap_coordinate: tuple[int, int] | None
    reason: str


@dataclass(frozen=True)
class BuilderBaseFindNowDetection:
    state: str
    score: float
    location: tuple[int, int] | None
    tap_coordinate: tuple[int, int] | None
    reason: str


@dataclass(frozen=True)
class BuilderBaseBattleEntryDetection:
    state: str
    score: float
    location: tuple[int, int] | None
    reason: str


def _project_path(project_dir: str | Path | None) -> Path:
    if project_dir is None:
        return Path(__file__).resolve().parents[2]
    return Path(project_dir)


def _load_screen(screenshot: object):
    screen = load_image(screenshot, cv2.IMREAD_COLOR)
    if screen is None:
        return None, "Screenshot could not be loaded"

    height, width = screen.shape[:2]
    if (width, height) != (SCREEN_WIDTH, SCREEN_HEIGHT):
        return None, (
            f"Unexpected screenshot size {width}x{height}; "
            f"expected {SCREEN_WIDTH}x{SCREEN_HEIGHT}"
        )

    return screen, ""


def _match_gray(
    screen,
    template_path: Path,
    roi_bounds: tuple[int, int, int, int] | None = None,
):
    template = load_image(template_path, cv2.IMREAD_GRAYSCALE)
    if template is None:
        return None, 0.0, None, f"Missing or unreadable template: {template_path}"

    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)

    if roi_bounds is None:
        x1, y1 = 0, 0
        search = gray
    else:
        x1, y1, x2, y2 = roi_bounds
        search = gray[y1:y2, x1:x2]

    th, tw = template.shape[:2]
    if th > search.shape[0] or tw > search.shape[1]:
        return template, 0.0, None, "Template is larger than detection region"

    match = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(match)

    absolute_location = (int(location[0] + x1), int(location[1] + y1))
    return template, float(score), absolute_location, ""


def detect_builder_base_attack_icon(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = ATTACK_ICON_THRESHOLD,
) -> BuilderBaseAttackDetection:
    """Locate the Builder Base Attack icon and calculate its tap center."""
    try:
        root = _project_path(project_dir)
        screen, error = _load_screen(screenshot)
        if screen is None:
            return BuilderBaseAttackDetection(
                "UNKNOWN", 0.0, None, None, error
            )

        template_path = (
            root / "assets" / "builder_base" / "Attack"
            / "builder_attack_icon.png"
        )
        template, score, location, error = _match_gray(
            screen, template_path, ATTACK_ICON_ROI
        )
        if error:
            return BuilderBaseAttackDetection(
                "UNKNOWN", score, location, None, error
            )

        if score < threshold:
            return BuilderBaseAttackDetection(
                "UNKNOWN",
                score,
                location,
                None,
                f"Attack icon score {score:.4f} below threshold {threshold:.2f}",
            )

        th, tw = template.shape[:2]
        tap_coordinate = (
            location[0] + tw // 2,
            location[1] + th // 2,
        )
        return BuilderBaseAttackDetection(
            "BUILDER_BASE_ATTACK_READY",
            score,
            location,
            tap_coordinate,
            f"Builder Base Attack icon matched ({score:.4f})",
        )

    except Exception as exc:
        return BuilderBaseAttackDetection(
            "UNKNOWN", 0.0, None, None, f"Detection error: {exc}"
        )


def detect_builder_find_now(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = FIND_NOW_THRESHOLD,
) -> BuilderBaseFindNowDetection:
    """Locate the Find Now control on the Builder Base attack screen."""
    try:
        root = _project_path(project_dir)
        screen, error = _load_screen(screenshot)
        if screen is None:
            return BuilderBaseFindNowDetection(
                "UNKNOWN", 0.0, None, None, error
            )

        template_path = (
            root / "assets" / "builder_base" / "Navigation"
            / "builder_find_now.png"
        )
        template, score, location, error = _match_gray(
            screen, template_path
        )
        if error:
            return BuilderBaseFindNowDetection(
                "UNKNOWN", score, location, None, error
            )

        if score < threshold:
            return BuilderBaseFindNowDetection(
                "UNKNOWN",
                score,
                location,
                None,
                f"Find Now score {score:.4f} below threshold {threshold:.2f}",
            )

        th, tw = template.shape[:2]
        tap_coordinate = (
            location[0] + tw // 2,
            location[1] + th // 2,
        )
        return BuilderBaseFindNowDetection(
            "BUILDER_FIND_NOW",
            score,
            location,
            tap_coordinate,
            f"Find Now control matched ({score:.4f})",
        )

    except Exception as exc:
        return BuilderBaseFindNowDetection(
            "UNKNOWN", 0.0, None, None, f"Detection error: {exc}"
        )


def detect_builder_base_active_battle(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = END_BATTLE_THRESHOLD,
) -> BuilderBaseBattleEntryDetection:
    """
    Detect an active Builder Base battle from the End Battle button alone.

    Deliberately does not inspect or depend on the battle countdown.
    """
    try:
        root = _project_path(project_dir)
        screen, error = _load_screen(screenshot)
        if screen is None:
            return BuilderBaseBattleEntryDetection(
                "UNKNOWN", 0.0, None, error
            )

        template_path = (
            root / "assets" / "builder_base" / "Attack"
            / "bb_end_battle.png"
        )
        template = load_image(template_path, cv2.IMREAD_UNCHANGED)
        if template is None:
            return BuilderBaseBattleEntryDetection(
                "UNKNOWN", 0.0, None,
                f"Missing or unreadable template: {template_path}",
            )

        if template.ndim == 3 and template.shape[2] == 4:
            template_gray = cv2.cvtColor(
                template[:, :, :3], cv2.COLOR_BGR2GRAY
            )
            mask = template[:, :, 3]
        else:
            template_gray = cv2.cvtColor(
                template, cv2.COLOR_BGR2GRAY
            ) if template.ndim == 3 else template
            mask = None

        x1, y1, x2, y2 = END_BATTLE_ROI
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        roi = gray[y1:y2, x1:x2]

        th, tw = template_gray.shape[:2]
        if th > roi.shape[0] or tw > roi.shape[1]:
            return BuilderBaseBattleEntryDetection(
                "UNKNOWN", 0.0, None,
                "End Battle template is larger than detection ROI",
            )

        if mask is not None:
            match = cv2.matchTemplate(
                roi,
                template_gray,
                cv2.TM_CCORR_NORMED,
                mask=mask,
            )
        else:
            match = cv2.matchTemplate(
                roi, template_gray, cv2.TM_CCORR_NORMED
            )

        _, score, _, location = cv2.minMaxLoc(match)
        score = float(score)
        absolute_location = (
            int(location[0] + x1),
            int(location[1] + y1),
        )

        if score >= threshold:
            return BuilderBaseBattleEntryDetection(
                "BUILDER_BATTLE_ACTIVE",
                score,
                absolute_location,
                f"End Battle button matched ({score:.4f})",
            )

        return BuilderBaseBattleEntryDetection(
            "UNKNOWN",
            score,
            absolute_location,
            f"End Battle score {score:.4f} below threshold {threshold:.2f}",
        )

    except Exception as exc:
        return BuilderBaseBattleEntryDetection(
            "UNKNOWN", 0.0, None, f"Detection error: {exc}"
        )
