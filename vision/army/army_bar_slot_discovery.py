"""Read-only discovery of horizontal army-bar card rectangles.

This module locates card geometry only. It does not identify troop types,
read quantities, interact with the emulator, or authorize deployment.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DiscoveredSlot:
    slot_id: str
    card_bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class SlotDiscoveryResult:
    accepted: bool
    slots: tuple[DiscoveredSlot, ...]
    reason: str
    image_width: int
    image_height: int


def _find_elevated_cyan_card(
    screenshot,
    *,
    y1: int,
    y2: int,
    min_width: int,
    max_width: int,
):
    """Locate one isolated elevated cyan card without fixed X positions."""
    search_top = max(0, y1 - 20)
    roi = screenshot[search_top:y2, :]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([80, 60, 60], dtype=np.uint8),
        np.array([110, 255, 255], dtype=np.uint8),
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        closed, connectivity=8
    )

    candidates = []

    for index in range(1, count):
        x, y, component_width, component_height, area = stats[index]
        top = search_top + int(y)
        bottom = top + int(component_height)

        if area < 5000:
            continue
        if not (min_width <= component_width <= max_width + 10):
            continue
        if not (125 <= component_height <= 160):
            continue
        if not (y1 - 20 <= top < y1):
            continue
        if not (y2 - 25 <= bottom <= y2 - 5):
            continue

        component = labels[
            y:y + component_height,
            x:x + component_width,
        ] == index

        column_support = component.sum(axis=0)
        peak = int(column_support.max())

        if peak <= 0:
            continue

        strong_columns = np.flatnonzero(
            column_support >= peak * 0.25
        )

        if len(strong_columns) == 0:
            continue

        left = x + int(strong_columns[0])
        right = x + int(strong_columns[-1])

        left = int(left)
        right = int(right)

        if min_width <= right - left <= max_width:
            candidates.append((left, right))

    return candidates[0] if len(candidates) == 1 else None


def _dash_sequence_starts(strip):
    sequences = set()
    for row in strip:
        # Try multiple levels so the dashes can stand out over bright scenery.
        for threshold in (105, 140, 175, 210):
            changes = np.flatnonzero(np.diff(np.r_[False, row >= threshold, False]))
            starts, ends = changes.reshape(-1, 2).T
            dashes = starts[(ends - starts >= 5) & (ends - starts <= 11)]
            spacing = np.diff(dashes)
            regular = (spacing >= 14) & (spacing <= 18)
            sequences.update(dashes[:-2][regular[:-1] & regular[1:]])
    return sequences


def _is_confirmed_empty_trailing_slot(gray, value, edge_map, bounds, previous):
    """Recognize the game's dashed, transparent placeholder after the last card.

    Aligned horizontal dashes identify the frame independently of the
    scenery visible through it. The vertical fallback also requires a dark
    interior because it has evidence from only one border.
    """
    left, top, right, bottom = bounds
    top_dashes = _dash_sequence_starts(gray[max(0, top - 5):top + 5, left:right])
    if top_dashes:
        bottom_dashes = _dash_sequence_starts(gray[bottom - 12:bottom, left:right])
        if any(
            start + offset in bottom_dashes
            for start in top_dashes
            for offset in (-1, 0, 1)
        ):
            return True

    interior = value[top + 14:bottom - 14, left + 12:right - 12]
    if not interior.size or interior.mean() > 100.0:
        return False

    previous_right = previous[1]
    if abs(left - previous_right) > 3:
        return False

    band = edge_map[5:-5, max(0, right - 2):min(edge_map.shape[1], right + 3)]
    if band.size == 0:
        return False
    edge_rows = (band > 0).any(axis=1)
    coverage = float(edge_rows.mean())
    padded = np.concatenate(([False], edge_rows, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    runs = changes.reshape(-1, 2)
    solid_runs = [end - start for start, end in runs if edge_rows[start:end].all()]
    gap_runs = [
        next_start - end
        for (_, end), (next_start, _) in zip(runs, runs[1:], strict=False)
    ]
    if (
        not solid_runs
        or not gap_runs
        or coverage >= 0.88
        or max(solid_runs) >= edge_rows.size * 0.5
        or max(gap_runs, default=0) < 6
    ):
        return False

    previous_interior = value[
        top + 14:bottom - 14, previous[0] + 12:previous_right - 12
    ]
    previous_value = previous_interior.mean() if previous_interior.size else 255.0
    return interior.mean() < previous_value * 0.55


def discover_army_bar_slots(
    screenshot,
    *,
    expected_size: tuple[int, int] = (1600, 900),
    y_bounds: tuple[int, int] = (745, 892),
    min_width: int = 85,
    max_width: int = 125,
    min_vertical_support: int = 18,
) -> SlotDiscoveryResult:
    """Find card rectangles and assign IDs from left to right."""
    def reject(reason, width=0, height=0):
        return SlotDiscoveryResult(False, (), reason, width, height)

    if not isinstance(screenshot, np.ndarray) or screenshot.size == 0:
        return reject("invalid or empty screenshot")

    if screenshot.ndim != 3 or screenshot.shape[2] != 3:
        return reject("expected a BGR color screenshot")

    height, width = screenshot.shape[:2]
    if (width, height) != expected_size:
        return reject(
            f"unexpected screenshot dimensions: {width}x{height}",
            width,
            height,
        )

    y1, y2 = y_bounds
    if not (0 <= y1 < y2 <= height):
        return reject("invalid army-bar vertical bounds", width, height)

    if (
        not isinstance(min_width, int)
        or not isinstance(max_width, int)
        or min_width < 1
        or max_width < min_width
    ):
        return reject("invalid card-width limits", width, height)

    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray[y1:y2, :], 35, 110)

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, 31)
    )
    vertical = cv2.morphologyEx(
        edges, cv2.MORPH_OPEN, vertical_kernel
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, 9)
    )
    vertical = cv2.morphologyEx(
        vertical, cv2.MORPH_CLOSE, close_kernel
    )

    strength = (vertical > 0).sum(axis=0).astype(np.float32)
    smooth = cv2.GaussianBlur(
        strength.reshape(1, -1), (1, 0), 2
    ).ravel()

    threshold = max(
        float(min_vertical_support),
        float(np.percentile(smooth, 75)) * 0.55,
    )
    active = smooth >= threshold

    runs = []
    start = None
    for x, on in enumerate(active):
        if on and start is None:
            start = x
        elif not on and start is not None:
            end = x - 1
            if end - start <= 8:
                runs.append(
                    (start, end, float(smooth[start:end + 1].max()))
                )
            start = None

    if start is not None:
        end = len(active) - 1
        if end - start <= 8:
            runs.append(
                (start, end, float(smooth[start:end + 1].max()))
            )

    boundaries = []
    for run_start, run_end, score in runs:
        center = (run_start + run_end) // 2
        if boundaries and center - boundaries[-1][0] <= 5:
            old_x, old_score = boundaries[-1]
            if score > old_score:
                boundaries[-1] = (center, score)
        else:
            boundaries.append((center, score))

    pairs = []
    for index, (left, left_score) in enumerate(boundaries):
        options = []
        for right, right_score in boundaries[index + 1:]:
            card_width = right - left
            if card_width > max_width:
                break
            if min_width <= card_width <= max_width:
                options.append((right, right_score, card_width))

        if options:
            right, right_score, card_width = max(
                options,
                key=lambda item: (
                    left_score + item[1]
                    - abs(item[2] - 110) * 0.2
                ),
            )
            pairs.append((left, right, left_score + right_score))

    # Prefer strong pairs; discard overlaps, then restore left-to-right order.
    selected = []
    for left, right, _ in sorted(
        pairs, key=lambda item: item[2], reverse=True
    ):
        if any(not (right <= old_left or left >= old_right)
               for old_left, old_right in selected):
            continue
        selected.append((left, right))

    selected.sort(key=lambda pair: pair[0])
    # Ignore a false card candidate that reaches the screenshot's right edge.
    selected = [
        (left, right)
        for left, right in selected
        if right < width - 2
    ]

    # Recover one card when its left edge is missing but its right edge
    # is detected immediately before the next card.
    recovered = []

    for previous, following in zip(selected, selected[1:], strict=False):
        previous_right = previous[1]
        next_left = following[0]
        gap = next_left - previous_right

        if not (140 <= gap <= 180):
            continue

        candidates = [
            (x, score)
            for x, score in boundaries
            if 1 <= next_left - x <= 30
            and min_width <= 110 <= max_width
            and previous_right < x - 110
        ]

        if len(candidates) != 1:
            continue

        right, _ = candidates[0]
        left = right - 110

        if left - previous_right < 0 or next_left - right < 0:
            continue

        recovered.append((left, right))

    selected.extend(recovered)

    # Recover one isolated elevated cyan card by replacing its
    # overlapping incorrect candidate, without adding another slot.
    elevated = _find_elevated_cyan_card(
        screenshot,
        y1=y1,
        y2=y2,
        min_width=min_width,
        max_width=max_width,
    )

    if elevated is not None:
        elevated_left, elevated_right = elevated

        overlaps = [
            index
            for index, (left, right) in enumerate(selected)
            if not (
                elevated_right <= left
                or elevated_left >= right
            )
        ]

        if len(overlaps) == 1:
            index = overlaps[0]
            current_left, current_right = selected[index]

            # Preserve an already-correct card boundary.
            if (
                abs(current_left - elevated_left) <= 8
                and abs(current_right - elevated_right) <= 8
            ):
                elevated = None

        if elevated is not None and len(overlaps) == 1:
            index = overlaps[0]
            previous_right = (
                selected[index - 1][1] if index > 0 else 0
            )
            next_left = (
                selected[index + 1][0]
                if index + 1 < len(selected)
                else width
            )

            if (
                previous_right <= elevated_left
                and elevated_right <= next_left
            ):
                selected[index] = (elevated_left, elevated_right)

    selected.sort(key=lambda pair: pair[0])
    # Ignore a false card candidate that reaches the screenshot's right edge.
    selected = [
        (left, right)
        for left, right in selected
        if right < width - 2
    ]

    empty_trailing_slots = 0
    value = screenshot.max(axis=2)
    while len(selected) >= 2:
        trailing = selected[-1]
        previous = selected[-2]
        if not _is_confirmed_empty_trailing_slot(
            gray,
            value,
            edges,
            (trailing[0], y1, trailing[1], y2),
            previous,
        ):
            break
        selected.pop()
        empty_trailing_slots += 1
    if not selected:
        return reject("no plausible card rectangles detected", width, height)

    slots = tuple(
        DiscoveredSlot(
            slot_id=f"s{index}",
            card_bounds=(left, y1, right, y2),
        )
        for index, (left, right) in enumerate(selected, start=1)
    )

    return SlotDiscoveryResult(
        True,
        slots,
        (
            f"detected {len(slots)} non-overlapping card candidates"
            + (
                f"; skipped {empty_trailing_slots} confirmed empty"
                f" {'slot' if empty_trailing_slots == 1 else 'slots'}"
                if empty_trailing_slots else ""
            )
        ),
        width,
        height,
    )
