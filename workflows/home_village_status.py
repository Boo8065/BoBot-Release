"""Read the Build panel without selecting or starting any upgrades."""

import logging
import re
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from core.lifecycle import ScreenRecoveryRequired, WorkflowCancelled
from core.windows_ocr import read_lines
from vision.attack_flow_detection import detect_button_template
from vision.digit_ocr import read_int
from workflows.builder_base_navigation import detect_home_village_combined


_CONTROLS = {
    "build": (1405, 715, 1583, 892),
    "close": (1548, 0, 1600, 58),
    "workers": (1172, 805, 1275, 850),
    "research": (1280, 805, 1375, 850),
    "pet": (1495, 805, 1599, 850),
}
_TAB_X = {"workers": 1190, "research": 1300, "pet": 1520}
_PET_NAMES = (
    "Angry Jelly", "Diggy", "Electro Owl", "Frosty", "L.A.S.S.I.",
    "Greedy Raven", "Mighty Yak", "Phoenix", "Poison Lizard", "Sneezy",
    "Spirit Fox", "Unicorn",
)
# Name hints are used only to correct OCR text, not as a fixed screen roster.
# Research names follow the Laboratory upgrade chart; pet names follow
# Supercell's Heroes & Pets list. Unknown names still fall back to OCR.
_RESEARCH_NAME_HINTS = (
    "Angry Spell", "Apprentice Warden", "Archer", "Baby Dragon",
    "Balloon", "Bat Spell", "Barbarian", "Bowler", "Clone Spell",
    "Druid", "Dragon", "Dragon Rider", "Earthquake Spell", "Electro Dragon",
    "Electro Titan", "Furnace", "Freeze Spell", "Giant", "Goblin", "Golem",
    "Haste Spell", "Headhunter", "Healer", "Healing Spell", "Hog Rider",
    "Ice Block Spell", "Ice Golem", "Invisibility Spell", "Jump Spell",
    "Lava Hound", "Lightning Spell", "Meteor Golem", "Miner", "Minion",
    "Overgrowth Spell", "P.E.K.K.A.", "Poison Spell", "Rage Spell",
    "Recall Spell", "Revive Spell", "Root Rider", "Ruin Witch",
    "Skeleton Spell", "Thrower", "Totem Spell", "Valkyrie", "Wall Breaker",
    "Witch", "Wizard", "Yeti",
)
_WORKER_NAME_HINTS = (
    "Archer Tower", "Laboratory", "Cannon", "Dragon Duke", "Hero Hall",
    "Clan Castle", "Archer Queen", "Barbarian King", "Royal Champion",
    "Minion Prince", "Grand Warden",
)


def _counter(frame, tab):
    offsets = {"workers": (1207, 1218, 1226, 1239),
               "research": (1316, 1328, 1337, 1347),
               "pet": (1532, 1544, 1552, 1563)}
    left, split_left, split_right, right = offsets[tab]
    free = read_int(frame[853:873, left:split_left], thr=220)
    total = read_int(frame[853:873, split_right:right], thr=220)
    if free is None or total is None or not 0 <= free <= total <= 9 or total == 0:
        return None
    return f"{free}/{total}"


def _label(crop, threshold):
    letters = np.where(crop.min(axis=2) > threshold, 0, 255).astype(np.uint8)
    canvas = cv2.copyMakeBorder(letters, 4, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
    lines = read_lines(cv2.resize(canvas, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    return lines[0]["text"].strip() if len(lines) == 1 else ""


def _active_upgrade_row(frame, tab=None):
    """Find the green active-upgrade progress bar and return its row bounds."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return None

    height, width = frame.shape[:2]
    search_top = min(height, 55)
    search_bottom = min(height, 180)
    if search_bottom <= search_top:
        return None
    search_height = search_bottom - search_top
    search_left = int(width * 0.68)
    hsv = cv2.cvtColor(
        frame[search_top:search_bottom, search_left:], cv2.COLOR_BGR2HSV
    )
    green = cv2.inRange(
        hsv,
        np.array([30, 70, 70], dtype=np.uint8),
        np.array([95, 255, 255], dtype=np.uint8),
    )
    support = np.count_nonzero(green, axis=1)
    # Pet upgrade bars can have only a narrow green fill near completion.
    # Keep the stricter threshold for other panels to avoid matching green
    # scenery or decorative elements as an active row.
    support_threshold = (
        max(8, int(width * 0.005))
        if tab == "pet"
        else max(55, int(width * 0.05))
    )
    active = support >= support_threshold

    bands = []
    start = None
    for y, is_active in enumerate(active):
        if is_active and start is None:
            start = y
        elif not is_active and start is not None:
            if 15 <= y - start <= 55:
                bands.append((start, y, int(support[start:y].sum())))
            start = None
    if start is not None and 15 <= search_height - start <= 55:
        bands.append((start, search_height, int(support[start:search_height].sum())))

    if not bands:
        return None

    top, bottom, _ = max(bands, key=lambda band: band[2])
    top += search_top
    bottom += search_top
    row_green = green[top - search_top:bottom - search_top]
    column_support = np.count_nonzero(row_green, axis=0)
    columns = np.flatnonzero(column_support >= max(2, (bottom - top) // 5))
    if len(columns) == 0:
        return None

    left = int(columns[0]) + search_left
    right = width - max(2, round(width * 0.01))
    if right - left < int(width * 0.18):
        return None
    return left, max(0, top - 5), right, min(height, bottom + 5)


def _name_candidates(crop):
    candidates = []
    for threshold in (125, 160, 180, 200, 220, 240):
        text = _label(crop, threshold)
        if re.fullmatch(r"[\w .'-]+", text) and any(char.isalpha() for char in text):
            candidates.append(text.strip())
    return candidates


def _name_consensus(candidates):
    """Choose the OCR variant most similar to the other threshold readings."""
    if not candidates:
        return ""

    def normalized(value):
        return re.sub(r"[^a-z0-9]", "", value.casefold())

    winner = max(
        candidates,
        key=lambda candidate: (
            sum(
                SequenceMatcher(None, normalized(candidate), normalized(other)).ratio()
                for other in candidates
            ),
            len(candidate),
        ),
    )
    return winner.title()


def _known_name(candidates, names, *, minimum_score=0.78, minimum_margin=0.05):
    """Correct noisy OCR only when several readings support a known name."""
    if not candidates or not names:
        return None

    def normalized(value):
        return re.sub(r"[^a-z0-9]", "", value.casefold())

    ranked = []
    for name in names:
        scores = sorted(
            (
                SequenceMatcher(None, normalized(candidate), normalized(name)).ratio()
                for candidate in candidates
            ),
            reverse=True,
        )
        top_scores = scores[: min(3, len(scores))]
        ranked.append((sum(top_scores) / len(top_scores), max(scores), name))

    ranked.sort(reverse=True)
    average, best_single, name = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
    if (
        average >= minimum_score
        and best_single >= minimum_score
        and average - runner_up >= minimum_margin
    ):
        return name
    return None


def _pet_name(name):
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    ranked = sorted(
        [
            (
            SequenceMatcher(
                None,
                normalized,
                re.sub(r"[^a-z0-9]", "", candidate.casefold()),
            ).ratio(),
            candidate,
            )
            for candidate in _PET_NAMES
        ],
        reverse=True,
    )
    if ranked and ranked[0][0] >= 0.78:
        if len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.04:
            return ranked[0][1]
    return name


def _normalize_timer(text):
    text = text.casefold()
    text = re.sub(
        r"(?<![a-z0-9])[ilt]{1,3}(?=\s*[dhms])",
        lambda match: "1" * len(match.group(0)),
        text,
    )
    text = re.sub(r"(?<![a-z0-9])z(?=\d)", "2", text)
    text = re.sub(r"(?<=\d)[bk8t](?=\s|$|[^a-z])", "h", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"(\d+[dhms])\s+[a-z]$", r"\1", text)
    text = re.sub(r"\s+", "", text)
    if not re.fullmatch(r"(?:\d+[dhms])+", text):
        return None
    tokens = re.findall(r"\d+[dhms]", text)
    units = [token[-1] for token in tokens]
    unit_order = {"d": 0, "h": 1, "m": 2, "s": 3}
    if len(set(units)) != len(units):
        return None
    if units != sorted(units, key=unit_order.__getitem__):
        return None
    return " ".join(tokens)


def _timer_components(value):
    return re.findall(r"\d+[dhms]", value.replace(" ", ""))


def _is_timer_suffix(shorter, longer):
    short_parts = _timer_components(shorter)
    long_parts = _timer_components(longer)
    return len(short_parts) < len(long_parts) and long_parts[-len(short_parts):] == short_parts


def _is_timer_prefix(shorter, longer):
    short_parts = _timer_components(shorter)
    long_parts = _timer_components(longer)
    return len(short_parts) < len(long_parts) and long_parts[:len(short_parts)] == short_parts


def _remaining_time(crop, fallback_crops=(), *, inspect_fallbacks=False):
    def read_variants(image, thresholds):
        values = []
        for threshold in thresholds:
            normalized = _normalize_timer(_label(image, threshold))
            if normalized:
                values.append(normalized)
        return values

    valid = read_variants(crop, (125, 160, 180, 200, 220, 240))
    base_counts = Counter(valid)
    has_partial_conflict = any(
        _is_timer_suffix(shorter, longer)
        for shorter in base_counts
        for longer in base_counts
        if shorter != longer
    )
    if fallback_crops and (
        inspect_fallbacks
        or not valid
        or max(base_counts.values(), default=0) < 2
        or has_partial_conflict
    ):
        for fallback in fallback_crops:
            valid.extend(read_variants(fallback, (125, 200)))

    counts = Counter(valid)
    if not valid:
        return "time unknown"

    # A shorter read such as "30m" can be a clipped version of "4h 30m".
    # Prefer a uniquely supported full duration when OCR also produced its suffix.
    longer = {
        candidate
        for candidate, count in counts.items()
        if count >= 2
        and any(
            _is_timer_suffix(shorter, candidate)
            or _is_timer_prefix(shorter, candidate)
            for shorter in counts
            if shorter != candidate
        )
    }
    if longer:
        longest_parts = max(len(_timer_components(value)) for value in longer)
        finalists = [value for value in longer if len(_timer_components(value)) == longest_parts]
        if len(finalists) == 1:
            return finalists[0]
        return "time unknown"

    ranked = counts.most_common()
    best_value, best_count = ranked[0]
    second_count = ranked[1][1] if len(ranked) > 1 else 0

    # Threshold variants are repeated readings of the same pixels, not
    # independent evidence. Require clear agreement and never resolve a tie
    # by preferring the longer-looking duration.
    required_votes = max(2, (len(valid) + 1) // 2)
    if best_count < required_votes or best_count <= second_count:
        return "time unknown"
    return best_value


def read_upgrade(frame, tab):
    row = _active_upgrade_row(frame, tab)
    if row is None:
        return "None" if _counter(frame, tab) == "1/1" else "Unknown"
    try:
        left, top, right, bottom = row
        panel_width = right - left
        name_crop = frame[
            top:bottom,
            left + max(2, round(panel_width * 0.025)):
            left + round(panel_width * 0.72),
        ]
        timer_crop = frame[
            top:bottom,
            left + round(panel_width * 0.77):right - max(2, round(panel_width * 0.025)),
        ]
        timer_left = left + round(panel_width * 0.77)
        timer_right = right - max(2, round(panel_width * 0.025))
        image_height, image_width = frame.shape[:2]
        x_widen = max(1, round(image_width * 0.0156))
        x_right = max(1, round(image_width * 0.005))
        y_widen = max(1, round(image_height * 0.0067))
        timer_fallbacks = (
            frame[top:bottom, max(0, timer_left - x_widen):timer_right],
            frame[top:bottom, timer_left:min(image_width, timer_right + x_right)],
            frame[max(0, top - y_widen):min(image_height, bottom + y_widen), timer_left:timer_right],
        )
        name_candidates = _name_candidates(name_crop)
        name_hints = {
            "workers": _WORKER_NAME_HINTS,
            "research": _RESEARCH_NAME_HINTS,
            "pet": _PET_NAMES,
        }[tab]
        name = _known_name(name_candidates, name_hints)
        if name is None:
            name = _name_consensus(name_candidates)
            if tab == "pet":
                name = _pet_name(name)
        if not re.fullmatch(r"[\w .'-]+", name) or not any(char.isalpha() for char in name):
            return "Unknown"
        timer = _remaining_time(
            timer_crop,
            timer_fallbacks,
            inspect_fallbacks=tab == "pet",
        )
    except RuntimeError as exc:
        logging.warning("[VILLAGE STATUS] %s OCR failed: %s", tab, exc)
        return "Unknown"
    return f"{name.title()} ({timer})"


def check_village_status(*, project_dir, capture, tap, cancelled, sleep=time.sleep):
    assets = Path(project_dir) / "assets" / "village_status"
    result = dict.fromkeys(_TAB_X, "Unknown")

    def ensure_running():
        if cancelled():
            raise WorkflowCancelled("Village status check cancelled.")

    def control(frame, name):
        match = detect_button_template(frame, assets / f"{name}.png", 0.84, roi=_CONTROLS[name])
        return match.center if match.found else None

    def wait(label, detect):
        matches = 0
        for _ in range(5):
            ensure_running()
            frame = capture(label)
            matches = matches + 1 if detect(frame) else 0
            if matches == 2:
                return frame
            sleep(0.35)
        return None

    def selected(frame, tab):
        x = _TAB_X[tab]
        return control(frame, "close") and np.median(frame[877:895, x:x + 20, 0]) > 105

    frame = capture("village_status_home")
    if detect_home_village_combined(frame).state != "HOME_VILLAGE_CANDIDATE":
        return result
    build = control(frame, "build")
    if build is None:
        return result
    ensure_running()
    tap(*build)
    try:
        frame = wait("village_status_panel", lambda frame: control(frame, "close"))
        for tab in _TAB_X:
            if frame is None:
                break
            if not selected(frame, tab):
                point = control(frame, tab)
                if point is None:
                    continue
                ensure_running()
                tap(*point)
                frame = wait(f"village_status_{tab}", lambda frame: selected(frame, tab))
                if frame is None:
                    break
            if tab == "workers":
                result[tab] = _counter(frame, tab) or "Unknown"
            else:
                result[tab] = read_upgrade(frame, tab)
    finally:
        ensure_running()
        frame = capture("village_status_close")
        close = control(frame, "close")
        if close is not None:
            tap(*close)
        if wait(
            "village_status_return",
            lambda frame: detect_home_village_combined(frame).state == "HOME_VILLAGE_CANDIDATE",
        ) is None:
            raise ScreenRecoveryRequired("Village status check could not verify return to Home Village.")
    return result
