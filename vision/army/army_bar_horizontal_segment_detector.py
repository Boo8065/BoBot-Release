from dataclasses import dataclass

import cv2
import numpy as np

from vision.army.army_bar_dynamic_crop import (
    extract_dynamic_card_crops,
    save_dynamic_card_crops,
)
from vision.army.army_bar_slot_discovery import (
    DiscoveredSlot,
    SlotDiscoveryResult,
)

SCAN_ROWS = (884, 888)
SCAN_RADIUS = 2
FRAGMENT_GAP = 4
MIN_SEGMENT_LENGTH = 20

CARD_TOP = 744
CARD_BOTTOM = 892


@dataclass
class HorizontalDetection:
    accepted: bool
    discovery: object
    row_884_segments: list[tuple[int, int]]
    row_888_segments: list[tuple[int, int]]
    reason: str


def extract_horizontal_segments(
    edges: np.ndarray,
    row: int,
    radius: int = SCAN_RADIUS,
    min_length: int = MIN_SEGMENT_LENGTH,
) -> list[tuple[int, int]]:
    height, width = edges.shape

    y1 = max(0, row - radius)
    y2 = min(height, row + radius + 1)

    if y1 >= y2:
        return []

    # A column is active when an edge appears anywhere
    # in the local horizontal-border neighborhood.
    active = np.any(edges[y1:y2, :] > 0, axis=0)

    segments = []
    start = None

    for x, value in enumerate(active):
        if value and start is None:
            start = x

        elif not value and start is not None:
            end = x

            if end - start >= min_length:
                segments.append((start, end))

            start = None

    if start is not None:
        end = width

        if end - start >= min_length:
            segments.append((start, end))

    return segments


def merge_local_fragments(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    intervals = sorted(intervals)

    if not intervals:
        return []

    groups = [list(intervals[0])]

    for x1, x2 in intervals[1:]:
        previous = groups[-1]

        if x1 - previous[1] <= FRAGMENT_GAP:
            previous[1] = max(previous[1], x2)
        else:
            groups.append([x1, x2])

    return [(x1, x2) for x1, x2 in groups]


def interval_overlap(
    a: tuple[int, int],
    b: tuple[int, int],
) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def reconcile_segments(
    primary_888: list[tuple[int, int]],
    secondary_884: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """
    Y=888 is primary.

    Y=884 is used only when two or more distinct local
    interval groups overlap one Y=888 segment.
    """

    result = []

    for primary in sorted(primary_888):
        overlapping = [
            interval
            for interval in secondary_884
            if interval_overlap(primary, interval) > 0
        ]

        groups = merge_local_fragments(overlapping)

        if len(groups) >= 2:
            result.extend(groups)
        else:
            result.append(primary)

    return sorted(set(result))


def detect_horizontal_card_slots(
    screenshot: np.ndarray,
) -> HorizontalDetection:
    if screenshot is None or not isinstance(screenshot, np.ndarray):
        return HorizontalDetection(
            False, None, [], [], "Invalid screenshot."
        )

    if screenshot.ndim != 3 or screenshot.shape[2] != 3:
        return HorizontalDetection(
            False, None, [], [], "Expected a BGR screenshot."
        )

    height, width = screenshot.shape[:2]

    if (width, height) != (1600, 900):
        return HorizontalDetection(
            False, None, [], [],
            f"Unexpected screenshot dimensions: {width}x{height}."
        )

    if CARD_TOP < 0 or CARD_BOTTOM > height or CARD_TOP >= CARD_BOTTOM:
        return HorizontalDetection(
            False, None, [], [], "Invalid card crop vertical bounds."
        )

    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    segments_884 = extract_horizontal_segments(edges, 884)
    segments_888 = extract_horizontal_segments(edges, 888)

    # Y=888 is the validated populated-card boundary signal.
    # Y=884 remains available for diagnostics only.
    intervals = sorted(segments_888)

    if not intervals:
        return HorizontalDetection(
            False, None, segments_884, segments_888,
            "No card intervals detected."
        )

    # Validate the result before exposing it to the crop module.
    previous_right = -1

    for x1, x2 in intervals:
        if not (0 <= x1 < x2 <= width):
            return HorizontalDetection(
                False, None, segments_884, segments_888,
                f"Out-of-bounds interval: {x1}:{x2}."
            )

        if x1 < previous_right:
            return HorizontalDetection(
                False, None, segments_884, segments_888,
                "Detected intervals overlap."
            )

        previous_right = x2

    slots = [
        DiscoveredSlot(
            slot_id=f"s{index}",
            card_bounds=(x1, CARD_TOP, x2, CARD_BOTTOM),
        )
        for index, (x1, x2) in enumerate(intervals, start=1)
    ]

    discovery = SlotDiscoveryResult(
        accepted=True,
        slots=slots,
        reason="Horizontal segment detection accepted.",
        image_width=width,
        image_height=height,
    )

    return HorizontalDetection(
        True,
        discovery,
        segments_884,
        segments_888,
        "Detection accepted.",
    )


def run_experiment(image_path: str, output_dir: str) -> None:
    from pathlib import Path

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Could not read screenshot: {image_path}")

    result = detect_horizontal_card_slots(image)

    print(f"Accepted: {result.accepted}")
    print(f"Reason: {result.reason}")
    print(f"Y884 segments: {len(result.row_884_segments)}")
    print(f"Y888 segments: {len(result.row_888_segments)}")

    if not result.accepted:
        return

    print(f"Detected cards: {len(result.discovery.slots)}")

    for slot in result.discovery.slots:
        print(f"{slot.slot_id}: {slot.card_bounds}")

    crops = extract_dynamic_card_crops(image, result.discovery)

    print(f"\nCrop extraction accepted: {crops.accepted}")
    print(f"Crop count: {len(crops.crops)}")
    print(f"Crop result: {crops.reason}")

    if not crops.accepted:
        return

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    save_dynamic_card_crops(crops, destination)

    overlay = image.copy()

    for slot in result.discovery.slots:
        x1, y1, x2, y2 = slot.card_bounds

        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            overlay,
            slot.slot_id.upper(),
            (x1 + 2, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    overlay_path = destination / "horizontal_detector_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    print(f"\nCrops saved to: {destination}")
    print(f"Overlay saved to: {overlay_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python -m vision.army.army_bar_horizontal_segment_detector "
            "<screenshot_path> <output_directory>"
        )

    run_experiment(sys.argv[1], sys.argv[2])

