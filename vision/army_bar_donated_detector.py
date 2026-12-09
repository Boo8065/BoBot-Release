from dataclasses import dataclass

import cv2
import numpy as np

DONATED = "donated"
REGULAR = "regular"
UNKNOWN = "unknown"

# The references describe only the normalized OUTER shield silhouette.
# Interior pixels, colors, and the shield's dividing design are not used.
_SHIELD_SHAPES = (
    np.array(
        [[917, 43], [958, 565], [792, 826], [375, 957],
         [42, 696], [0, 87], [333, 0]],
        dtype=np.int32,
    ).reshape(-1, 1, 2),
    np.array(
        [[957, 87], [565, 913], [435, 957], [43, 696],
         [0, 87], [348, 0]],
        dtype=np.int32,
    ).reshape(-1, 1, 2),
)

# Threshold is used only to extract a candidate silhouette. Shape matching
# then compares convex hulls, which suppresses internal artwork and seams.
_GRAYSCALE_THRESHOLD = 85
_MIN_CANDIDATE_AREA = 150.0
_MAX_CANDIDATE_AREA = 280.0
_MIN_SHAPE_SIMILARITY = 0.20


@dataclass(frozen=True)
class DonatedMarkerResult:
    state: str
    confidence: float
    best_score: float
    second_score: float
    reason: str


def load_donated_templates(directory=None) -> tuple[np.ndarray, ...]:
    """Return normalized outer-shield silhouette references.

    `directory` remains accepted for call-site compatibility. The detector no
    longer loads image templates because image matching was sensitive to the
    shield's internal design and color.
    """
    return tuple(shape.copy() for shape in _SHIELD_SHAPES)


def _invalid(reason: str) -> DonatedMarkerResult:
    return DonatedMarkerResult(UNKNOWN, 0.0, 0.0, 0.0, reason)


def _candidate_contours(roi: np.ndarray):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(
        gray, _GRAYSCALE_THRESHOLD, 255, cv2.THRESH_BINARY
    )
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not (_MIN_CANDIDATE_AREA <= area <= _MAX_CANDIDATE_AREA):
            continue

        x, y, width, height = cv2.boundingRect(contour)

        # Position-tolerant search across the full badge area. In particular,
        # this permits the live Freeze shield to sit farther right than Rage.
        if not (3 <= x <= 26 and 2 <= y <= 12):
            continue
        if not (20 <= width <= 28 and 19 <= height <= 27):
            continue

        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0:
            continue

        solidity = area / hull_area
        if not (0.48 <= solidity <= 0.68):
            continue

        candidates.append((contour, hull, (x, y, width, height)))

    return candidates


def _normalize_contour(contour: np.ndarray, bounds) -> np.ndarray:
    x, y, width, height = bounds
    points = contour.reshape(-1, 2).astype(np.float32)
    points[:, 0] = (points[:, 0] - x) * 1000.0 / width
    points[:, 1] = (points[:, 1] - y) * 1000.0 / height
    return np.rint(points).astype(np.int32).reshape(-1, 1, 2)


def detect_donated_marker(
    card_image: np.ndarray,
    templates: tuple[np.ndarray, ...] | None = None,
) -> DonatedMarkerResult:
    """Detect a donated shield using its external silhouette only."""
    if (
        not isinstance(card_image, np.ndarray)
        or card_image.size == 0
        or card_image.ndim != 3
        or card_image.shape[2] != 3
    ):
        return _invalid("invalid card image")

    if templates is None:
        templates = load_donated_templates()

    if not templates:
        return _invalid("no donated-shield shape references")

    if any(
        not isinstance(shape, np.ndarray)
        or shape.ndim != 3
        or shape.shape[1:] != (1, 2)
        or len(shape) < 4
        for shape in templates
    ):
        return _invalid("invalid donated-shield shape reference")

    roi = card_image[:51, :48]
    if roi.shape[0] < 42 or roi.shape[1] < 40:
        return _invalid("card is too small for shield analysis")

    candidates = _candidate_contours(roi)
    if not candidates:
        return DonatedMarkerResult(
            REGULAR, 1.0, 1.0, 1.0,
            "no shield-shaped outer contour detected",
        )

    scores = []
    for _, hull, bounds in candidates:
        normalized = _normalize_contour(hull, bounds)
        for reference in templates:
            score = float(
                cv2.matchShapes(
                    normalized,
                    reference,
                    cv2.CONTOURS_MATCH_I1,
                    0.0,
                )
            )
            if not np.isfinite(score):
                return _invalid("shield shape comparison was invalid")
            scores.append(score)

    scores.sort()
    best = scores[0]
    second = scores[1] if len(scores) > 1 else 1.0

    if best <= _MIN_SHAPE_SIMILARITY:
        return DonatedMarkerResult(
            DONATED,
            max(0.0, 1.0 - best),
            best,
            second,
            "donated shield outer silhouette detected",
        )

    return DonatedMarkerResult(
        UNKNOWN,
        0.0,
        best,
        second,
        "ambiguous shield-like contour; source not classified",
    )
