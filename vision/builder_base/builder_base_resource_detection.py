"""Read-only detection of Builder Base Gold, Elixir, and Gem markers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image

DEFAULT_THRESHOLD = 0.78
RESOURCE_ORDER = ("gold", "elixir", "gem")
SCREEN_SIZE = (1600, 900)
TEMPLATE_DIRECTORY = Path("assets") / "builder_base" / "Navigation"
TEMPLATE_FILES = {
    "gold": "builder_base_gold_icon.png",
    "elixir": "builder_base_elixir_icon.png",
    "gem": "builder_base_gem_icon.png",
}
RESOURCE_SEARCH_ROI = (160, 130, 1240, 740)


@dataclass(frozen=True)
class BuilderBaseResourceTarget:
    resource: str
    x: int
    y: int
    width: int
    height: int
    score: float
    template: str

    @property
    def tap_point(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


@dataclass(frozen=True)
class BuilderBaseResourceDetection:
    targets: tuple[BuilderBaseResourceTarget, ...]
    counts: dict[str, int]
    notes: tuple[str, ...]


def _nms(
    candidates: list[BuilderBaseResourceTarget],
    min_distance: float = 28.0,
) -> list[BuilderBaseResourceTarget]:
    kept: list[BuilderBaseResourceTarget] = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        cx, cy = candidate.tap_point
        if any(
            ((cx - prior.tap_point[0]) ** 2 + (cy - prior.tap_point[1]) ** 2)
            ** 0.5 < min_distance
            for prior in kept
        ):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda item: (item.y, item.x))


def detect_builder_base_resource_markers(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    template_dir: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> BuilderBaseResourceDetection:
    """Find current-frame Builder Base collection markers without tapping."""
    if project_dir is None:
        project_dir = Path(__file__).resolve().parents[2]
    else:
        project_dir = Path(project_dir)
    if template_dir is None:
        template_dir = project_dir / TEMPLATE_DIRECTORY
    else:
        template_dir = Path(template_dir)
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")

    screen = load_image(screenshot, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Unable to read screenshot: {screenshot}")
    height, width = screen.shape[:2]
    if (width, height) != SCREEN_SIZE:
        raise ValueError(
            f"Unexpected screenshot size {width}x{height}; "
            f"expected {SCREEN_SIZE[0]}x{SCREEN_SIZE[1]}"
        )

    found: list[BuilderBaseResourceTarget] = []
    notes: list[str] = []
    for resource in RESOURCE_ORDER:
        filename = TEMPLATE_FILES[resource]
        template_path = template_dir / filename
        template = load_image(template_path, cv2.IMREAD_COLOR)
        if template is None:
            raise FileNotFoundError(
                f"Builder Base marker template missing or unreadable: {template_path}"
            )
        template_height, template_width = template.shape[:2]
        if template_height > height or template_width > width:
            raise ValueError(f"Template larger than screenshot: {template_path}")

        x1, y1, x2, y2 = RESOURCE_SEARCH_ROI
        search_region = screen[y1:y2, x1:x2]
        response = cv2.matchTemplate(
            search_region, template, cv2.TM_CCOEFF_NORMED
        )
        ys, xs = np.where(response >= threshold)
        candidates = [
            BuilderBaseResourceTarget(
                resource=resource,
                x=int(x + x1),
                y=int(y + y1),
                width=template_width,
                height=template_height,
                score=float(response[y, x]),
                template=filename,
            )
            for y, x in zip(ys, xs, strict=True)
        ]
        deduplicated = _nms(candidates)
        found.extend(deduplicated)
        notes.append(
            f"{resource}: {len(deduplicated)} marker candidate(s) "
            f"at threshold {threshold:.2f}"
        )

    found.sort(key=lambda item: (RESOURCE_ORDER.index(item.resource), item.y, item.x))
    counts = {
        resource: sum(target.resource == resource for target in found)
        for resource in RESOURCE_ORDER
    }
    return BuilderBaseResourceDetection(tuple(found), counts, tuple(notes))


def select_builder_base_collection_targets(
    detection: BuilderBaseResourceDetection,
) -> tuple[BuilderBaseResourceTarget, ...]:
    """Select the highest-scoring current-frame marker for each available type."""
    selected = []
    for resource in RESOURCE_ORDER:
        candidates = [
            target for target in detection.targets if target.resource == resource
        ]
        if candidates:
            selected.append(max(candidates, key=lambda target: target.score))
    return tuple(selected)
