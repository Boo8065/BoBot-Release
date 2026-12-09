from dataclasses import dataclass

import cv2
import numpy as np

GAP = "GAP"
FRAME_TRANSITION = "FRAME_TRANSITION"
CARD_INTERIOR = "CARD_INTERIOR"
UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class BoundaryEvidence:
    x: int
    classification: str
    brightness: float
    dark_fraction: float
    edge_density: float
    local_contrast: float
    confidence: float


@dataclass(frozen=True)
class BoundaryClassificationResult:
    accepted: bool
    classifications: list[BoundaryEvidence]
    reason: str


def classify_army_bar_boundaries(
    screenshot,
    y_bounds=(745, 892),
    window_radius=3,
):
    """
    Experimental per-column army-bar classifier.

    This is diagnostic only. It does not discover or accept card
    rectangles and must not be used for troop recognition/deployment.
    """
    if screenshot is None:
        return BoundaryClassificationResult(
            False, [], "Screenshot is missing"
        )

    if not isinstance(screenshot, np.ndarray):
        return BoundaryClassificationResult(
            False, [], "Screenshot must be a NumPy array"
        )

    if screenshot.ndim != 3 or screenshot.shape[2] != 3:
        return BoundaryClassificationResult(
            False, [], "Screenshot must be a BGR image"
        )

    height, width = screenshot.shape[:2]
    y1, y2 = y_bounds

    if not (0 <= y1 < y2 <= height):
        return BoundaryClassificationResult(
            False, [], "Invalid army-bar vertical bounds"
        )

    if window_radius < 1:
        return BoundaryClassificationResult(
            False, [], "Window radius must be positive"
        )

    roi = screenshot[y1:y2, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    # Per-column visual measurements.
    brightness = np.mean(gray, axis=0)
    dark_fraction = np.mean(gray < 55, axis=0)
    edge_density = np.mean(edges > 0, axis=0)

    # Local brightness contrast around each X coordinate.
    local_contrast = np.zeros(width, dtype=np.float32)

    for x in range(width):
        left = max(0, x - window_radius)
        right = min(width, x + window_radius + 1)

        left_band = brightness[left:x] if x > left else brightness[left:x+1]
        right_band = (
            brightness[x+1:right]
            if x + 1 < right
            else brightness[x:right]
        )

        if len(left_band) and len(right_band):
            local_contrast[x] = abs(
                float(np.mean(left_band)) -
                float(np.mean(right_band))
            )

    # Adaptive reference values from this screenshot.
    dark_limit = float(np.quantile(dark_fraction, 0.20))
    brightness_floor = float(np.quantile(brightness, 0.30))
    edge_high = float(np.quantile(edge_density, 0.75))
    edge_low = float(np.quantile(edge_density, 0.40))
    contrast_high = float(np.quantile(local_contrast, 0.75))

    output = []

    for x in range(width):
        b = float(brightness[x])
        d = float(dark_fraction[x])
        e = float(edge_density[x])
        c = float(local_contrast[x])

        classification = UNKNOWN
        confidence = 0.0

        # A gap should be relatively dark and have limited edge activity.
        if d >= dark_limit and e <= edge_low:
            classification = GAP
            confidence = min(
                1.0,
                0.5 * (d / max(dark_limit, 1e-6)) +
                0.5 * (1.0 - e / max(edge_low, 1e-6))
            )

        # A frame transition should show strong vertical-edge evidence
        # and a local brightness change.
        elif e >= edge_high and c >= contrast_high:
            classification = FRAME_TRANSITION
            confidence = min(
                1.0,
                0.5 * (e / max(edge_high, 1e-6)) +
                0.5 * (c / max(contrast_high, 1e-6))
            )

        # Interior is a provisional class, not a verified card identity.
        elif b >= brightness_floor and e <= edge_high:
            classification = CARD_INTERIOR
            confidence = 0.50

        output.append(
            BoundaryEvidence(
                x=x,
                classification=classification,
                brightness=b,
                dark_fraction=d,
                edge_density=e,
                local_contrast=c,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
            )
        )

    return BoundaryClassificationResult(
        True,
        output,
        "Diagnostic classification completed",
    )
