from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image

RESOURCE_LIMITS = {"gold": 7, "elixir": 7, "dark_elixir": 3}
DEFAULT_THRESHOLD = 0.78


@dataclass(frozen=True)
class ResourceTarget:
    resource: str
    x: int
    y: int
    width: int
    height: int
    score: float
    template: str

    @property
    def tap_point(self) -> tuple[int, int]:
        """Center of the matched marker; not yet approved as a building tap point."""
        return (self.x + self.width // 2, self.y + self.height // 2)


@dataclass(frozen=True)
class ResourceDetectionResult:
    targets: tuple[ResourceTarget, ...]
    counts: dict[str, int]
    notes: tuple[str, ...]


_TEMPLATE_FILES = {
    "gold": "HV_Gold_Icon_Tight.png",
    "elixir": "HV_Elixir_Icon_Tight.png",
    "dark_elixir": "HV_DarkElixir_Icon_Tight.png",
}


def _nms(
    candidates: list[ResourceTarget],
    min_distance: float = 28.0,
) -> list[ResourceTarget]:
    """Keep high-confidence matches while suppressing duplicate nearby matches."""
    kept: list[ResourceTarget] = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        cx, cy = candidate.tap_point
        duplicate = False
        for prior in kept:
            px, py = prior.tap_point
            if ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 < min_distance:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return sorted(kept, key=lambda item: (item.y, item.x))


def detect_hv_resource_markers(
    screenshot_path: object,
    template_dir: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> ResourceDetectionResult:
    """Read-only detection of HV resource marker icons. This function never taps."""
    if template_dir is None:
        template_dir = Path(__file__).resolve().parents[2] / "assets" / "resources"
    template_dir = Path(template_dir)

    screen = load_image(screenshot_path, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Unable to read screenshot: {screenshot_path}")
    height, width = screen.shape[:2]
    if (width, height) != (1600, 900):
        raise ValueError(
            f"Unexpected screenshot size {width}x{height}; expected 1600x900"
        )
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")

    found: list[ResourceTarget] = []
    notes: list[str] = []
    for resource, filename in _TEMPLATE_FILES.items():
        path = template_dir / filename
        template = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if template is None:
            raise FileNotFoundError(
                f"Resource template not found or unreadable: {path}"
            )
        th, tw = template.shape[:2]
        if th > height or tw > width:
            raise ValueError(f"Template larger than screenshot: {path}")

        response = cv2.matchTemplate(screen, template, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(response >= threshold)
        candidates = [
            ResourceTarget(
                resource=resource,
                x=int(x),
                y=int(y),
                width=tw,
                height=th,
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

    # Stable order for logs; caller can apply per-resource caps separately.
    found.sort(key=lambda item: (item.resource, item.y, item.x))
    counts = {
        resource: sum(t.resource == resource for t in found)
        for resource in RESOURCE_LIMITS
    }
    return ResourceDetectionResult(tuple(found), counts, tuple(notes))


def select_collection_candidates(
    result: ResourceDetectionResult,
) -> tuple[ResourceTarget, ...]:
    """Select capped candidates; skip absent or uncertain resource types."""
    selected: list[ResourceTarget] = []
    for resource, limit in RESOURCE_LIMITS.items():
        matches = sorted(
            (target for target in result.targets if target.resource == resource),
            key=lambda item: item.score,
            reverse=True,
        )
        selected.extend(matches[:limit])
    return tuple(selected)

