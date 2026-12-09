from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


DIGIT_ROI = (29, 58, 0, 36)


@dataclass(frozen=True)
class QuantityMatchV31:
    count: int | None
    full_score: float | None
    roi_score: float | None
    accepted: bool
    reason: str


def _normalize(image):
    if image is None or not isinstance(image, np.ndarray):
        return None
    if image.size == 0 or image.ndim not in (2, 3):
        return None
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape != (42, 58):
        return None

    image = image.astype(np.float32)
    lo, hi = np.percentile(image, (5, 95))
    if hi <= lo:
        return None
    return np.clip((image - lo) * 255.0 / (hi - lo), 0, 255)


def _corr(a, b):
    a = a.astype(np.float32).ravel().copy()
    b = b.astype(np.float32).ravel().copy()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return -1.0
    return float(np.dot(a, b) / denom)


def _scores(candidate, templates, roi=None):
    scores = {}
    for count, images in templates.items():
        valid = []
        for image in images:
            normalized = _normalize(image)
            if normalized is None:
                continue
            valid.append(normalized)
        if not valid:
            continue

        a = candidate
        if roi is not None:
            x1, x2, y1, y2 = roi
            a = a[y1:y2, x1:x2]
            valid = [im[y1:y2, x1:x2] for im in valid]

        scores[int(count)] = max(_corr(a, im) for im in valid)
    return scores


def match_quantity_badge_v3_1(
    badge_image,
    templates: Mapping[int, list],
    *,
    threshold: float = 0.90,
    min_margin: float = 0.04,
    roi_threshold: float = 0.75,
    roi_min_margin: float = 0.04,
    allowed_counts=None,
) -> QuantityMatchV31:
    """Experimental V3.1 digit-ROI matcher. Never performs game actions."""
    if not 0.0 <= threshold <= 1.0 or not 0.0 <= roi_threshold <= 1.0:
        return QuantityMatchV31(None, None, None, False, "invalid threshold")
    if min_margin < 0 or roi_min_margin < 0:
        return QuantityMatchV31(None, None, None, False, "invalid margin")

    candidate = _normalize(badge_image)
    if candidate is None:
        return QuantityMatchV31(None, None, None, False, "invalid badge image")

    filtered = {}
    allowed = set(allowed_counts) if allowed_counts is not None else None
    for count, images in templates.items():
        try:
            count = int(count)
        except (TypeError, ValueError):
            continue
        if not 1 <= count <= 99 or (allowed is not None and count not in allowed):
            continue
        filtered[count] = images

    full = _scores(candidate, filtered)
    roi = _scores(candidate, filtered, roi=DIGIT_ROI)
    if len(full) < 2 or len(roi) < 2:
        return QuantityMatchV31(None, None, None, False, "insufficient reference labels")

    full_rank = sorted(full.items(), key=lambda item: item[1], reverse=True)
    roi_rank = sorted(roi.items(), key=lambda item: item[1], reverse=True)
    full_count, full_score = full_rank[0]
    roi_count, roi_score = roi_rank[0]
    full_margin = full_score - full_rank[1][1]
    roi_margin = roi_score - roi_rank[1][1]

    if full_count != roi_count:
        return QuantityMatchV31(
            None, full_score, roi_score, False,
            f"full/ROI disagreement (x{full_count} vs x{roi_count})"
        )
    if full_score < threshold:
        return QuantityMatchV31(
            None, full_score, roi_score, False, "full badge score below threshold"
        )
    if roi_score < roi_threshold:
        return QuantityMatchV31(
            None, full_score, roi_score, False, "ROI score below threshold"
        )
    if full_margin < min_margin:
        return QuantityMatchV31(
            None, full_score, roi_score, False, "full badge margin too small"
        )
    if roi_margin < roi_min_margin:
        return QuantityMatchV31(
            None, full_score, roi_score, False, "ROI margin too small"
        )

    return QuantityMatchV31(
        full_count, full_score, roi_score, True, "both signals agree"
    )


def load_template_folder(folder: Path):
    """Load filenames like slot_01_x8.png into count-indexed image lists."""
    import re
    pattern = re.compile(r"slot_\d+_x(\d+)\.png$", re.I)
    templates = {}
    for path in sorted(Path(folder).glob("slot_*_x*.png")):
        match = pattern.match(path.name)
        if not match:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            templates.setdefault(int(match.group(1)), []).append(image)
    return templates


