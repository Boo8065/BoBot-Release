"""Read-only template detection for Builder Base Clock Tower activation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image

SCREEN_SIZE = (1600, 900)
CLOCK_TOWER_TEMPLATE = (
    Path("assets") / "builder_base" / "Navigation" / "clock_tower_icon.png"
)
FREE_BOOST_TEMPLATE = (
    Path("assets") / "builder_base" / "Navigation" / "free_boost.png"
)
BOOST_CONFIRMATION_TEMPLATE = (
    Path("assets") / "builder_base" / "Navigation" / "builder_base_boost.png"
)
CLOCK_TOWER_ROI = (200, 80, 1240, 780)
FREE_BOOST_ROI = (500, 500, 1200, 850)
BOOST_CONFIRMATION_ROI = (400, 400, 1200, 800)
CLOCK_TOWER_THRESHOLD = 0.80
FREE_BOOST_THRESHOLD = 0.82
BOOST_CONFIRMATION_THRESHOLD = 0.82
CLOCK_TOWER_ICON_SCALES = (0.85, 1.0, 1.15)


@dataclass(frozen=True)
class BuilderBaseTemplateDetection:
    state: str
    score: float
    location: tuple[int, int] | None
    bounds: tuple[int, int, int, int] | None
    template: str | None
    reason: str


def _match_transparent_template(
    screen: np.ndarray,
    template_path: Path,
    *,
    roi: tuple[int, int, int, int],
    scales: tuple[float, ...],
) -> tuple[float, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    height, width = screen.shape[:2]
    if (width, height) != SCREEN_SIZE:
        raise ValueError(
            f"Unexpected screenshot size {width}x{height}; "
            f"expected {SCREEN_SIZE[0]}x{SCREEN_SIZE[1]}"
        )

    x1, y1, x2, y2 = roi
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid 1600x900 search region: {roi}")
    search = cv2.cvtColor(screen[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    template = load_image(template_path, cv2.IMREAD_UNCHANGED)
    if template is None:
        raise FileNotFoundError(f"Template missing or unreadable: {template_path}")
    if template.ndim != 3 or template.shape[2] != 4:
        raise ValueError(f"Expected an alpha template: {template_path}")

    alpha = template[:, :, 3]
    visible_points = cv2.findNonZero((alpha > 8).astype("uint8"))
    if visible_points is None:
        raise ValueError(f"Template has no visible alpha pixels: {template_path}")
    visible_points = visible_points.reshape(-1, 2)
    visible_x = visible_points[:, 0]
    visible_y = visible_points[:, 1]
    left, right = int(visible_x.min()), int(visible_x.max()) + 1
    top, bottom = int(visible_y.min()), int(visible_y.max()) + 1
    template_bgr = template[top:bottom, left:right, :3]
    template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    alpha_mask = (alpha[top:bottom, left:right] > 8).astype("uint8") * 255

    best_score = -1.0
    best_location = None
    best_bounds = None
    for scale in scales:
        if not isinstance(scale, (int, float)) or scale <= 0:
            raise ValueError("template scales must be positive")
        resized_width = max(8, round(template_bgr.shape[1] * scale))
        resized_height = max(8, round(template_bgr.shape[0] * scale))
        if resized_width > search.shape[1] or resized_height > search.shape[0]:
            continue
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized_template = cv2.resize(
            template_gray,
            (resized_width, resized_height),
            interpolation=interpolation,
        )
        resized_mask = cv2.resize(
            alpha_mask,
            (resized_width, resized_height),
            interpolation=cv2.INTER_NEAREST,
        )
        response = cv2.matchTemplate(
            search,
            resized_template,
            cv2.TM_CCOEFF_NORMED,
            mask=resized_mask,
        )
        # Masked CCOEFF can return infinities over uniform areas. Treat those
        # entries as non-matches so a popup cannot be "found" at an invalid score.
        response = np.nan_to_num(response, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, score, _, location = cv2.minMaxLoc(response)
        score = float(score)
        if score > best_score:
            best_score = score
            screen_x = x1 + int(location[0])
            screen_y = y1 + int(location[1])
            best_location = (
                screen_x + resized_width // 2,
                screen_y + resized_height // 2,
            )
            best_bounds = (
                screen_x,
                screen_y,
                screen_x + resized_width,
                screen_y + resized_height,
            )

    return best_score, best_location, best_bounds


def detect_builder_base_clock_tower(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = CLOCK_TOWER_THRESHOLD,
    roi: tuple[int, int, int, int] = CLOCK_TOWER_ROI,
    scales: tuple[float, ...] | None = None,
) -> BuilderBaseTemplateDetection:
    """Find the floating Clock Tower marker icon in one Builder Base frame."""
    root = (
        Path(project_dir)
        if project_dir is not None
        else Path(__file__).resolve().parents[2]
    )
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    screen = load_image(screenshot, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Screenshot is missing or unreadable: {screenshot}")

    scale_options = scales or CLOCK_TOWER_ICON_SCALES
    path = root / CLOCK_TOWER_TEMPLATE
    score, location, bounds = _match_transparent_template(
        screen,
        path,
        roi=roi,
        scales=scale_options,
    )
    filename = path.name
    if location is None or bounds is None:
        return BuilderBaseTemplateDetection(
            "NOT_FOUND", 0.0, None, None, filename,
            "No usable Clock Tower icon match was produced",
        )
    if score < threshold:
        return BuilderBaseTemplateDetection(
            "NOT_FOUND", score, location, bounds, filename,
            f"Best Clock Tower score {score:.4f} below threshold {threshold:.2f}",
        )
    return BuilderBaseTemplateDetection(
        "CLOCK_TOWER_FOUND", score, location, bounds, filename,
        f"{filename} matched at {location} with score {score:.4f}",
    )


def detect_builder_base_free_boost(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = FREE_BOOST_THRESHOLD,
    roi: tuple[int, int, int, int] = FREE_BOOST_ROI,
) -> BuilderBaseTemplateDetection:
    """Find the Free Boost button image after opening the Clock Tower."""
    root = (
        Path(project_dir)
        if project_dir is not None
        else Path(__file__).resolve().parents[2]
    )
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    screen = load_image(screenshot, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Screenshot is missing or unreadable: {screenshot}")
    score, location, bounds = _match_transparent_template(
        screen,
        root / FREE_BOOST_TEMPLATE,
        roi=roi,
        scales=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2),
    )
    if location is None or bounds is None or score < threshold:
        return BuilderBaseTemplateDetection(
            "NOT_FOUND", max(0.0, score), location, bounds,
            FREE_BOOST_TEMPLATE.name,
            f"Free Boost not found at threshold {threshold:.2f} (score={score:.4f})",
        )
    return BuilderBaseTemplateDetection(
        "FREE_BOOST_FOUND", score, location, bounds,
        FREE_BOOST_TEMPLATE.name,
        f"Free Boost matched at {location} with score {score:.4f}",
    )


def detect_builder_base_boost_confirmation(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = BOOST_CONFIRMATION_THRESHOLD,
    roi: tuple[int, int, int, int] = BOOST_CONFIRMATION_ROI,
) -> BuilderBaseTemplateDetection:
    """Find the green Boost confirmation button after choosing Free Boost."""
    root = (
        Path(project_dir)
        if project_dir is not None
        else Path(__file__).resolve().parents[2]
    )
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    screen = load_image(screenshot, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Screenshot is missing or unreadable: {screenshot}")
    score, location, bounds = _match_transparent_template(
        screen,
        root / BOOST_CONFIRMATION_TEMPLATE,
        roi=roi,
        scales=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2),
    )
    if location is None or bounds is None or score < threshold:
        return BuilderBaseTemplateDetection(
            "NOT_FOUND", max(0.0, score), location, bounds,
            BOOST_CONFIRMATION_TEMPLATE.name,
            "Boost confirmation not found at threshold "
            f"{threshold:.2f} (score={score:.4f})",
        )
    return BuilderBaseTemplateDetection(
        "BOOST_CONFIRMATION_FOUND", score, location, bounds,
        BOOST_CONFIRMATION_TEMPLATE.name,
        f"Boost confirmation matched at {location} with score {score:.4f}",
    )
