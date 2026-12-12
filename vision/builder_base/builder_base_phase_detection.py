"""Fail-closed visual detection of Builder Base battle phases."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image


class BuilderBasePhase(str, Enum):
    UNKNOWN = "unknown"
    PHASE1 = "phase1"
    PHASE2 = "phase2"


@dataclass(frozen=True)
class BuilderBasePhaseDetection:
    phase: BuilderBasePhase
    gate_score: float | None = None
    end_battle_small_score: float | None = None
    end_battle_large_score: float | None = None
    preparation_countdown_score: float | None = None
    available_troop_cards: int | None = None
    reason: str = ""
    error: str | None = None
    phase1_signals_present: bool = False


# Coordinates use (left, top, right, bottom).
_GATE_ROI = (100, 0, 600, 350)
_END_BATTLE_ROI = (0, 520, 350, 730)
_PREPARATION_COUNTDOWN_ROI = (650, 0, 950, 105)

_GATE_SCALES = (0.95, 1.00, 1.05)
_END_SMALL_SCALES = (0.45, 0.50, 0.55)
_END_LARGE_SCALES = (0.95, 1.00, 1.05)
_GATE_THRESHOLD = 0.96
_END_SMALL_THRESHOLD = 0.89
_END_LARGE_THRESHOLD = 0.98
_PREPARATION_COUNTDOWN_THRESHOLD = 0.70
_PREPARATION_MIN_AVAILABLE_TROOPS = 3
_PREPARATION_COUNTDOWN_SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)

_EXPECTED_SIZE = (1600, 900)


def _unknown(reason: str, error: str | None = None) -> BuilderBasePhaseDetection:
    return BuilderBasePhaseDetection(
        phase=BuilderBasePhase.UNKNOWN,
        reason=reason,
        error=error,
    )


def _load_template(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Return grayscale template and binary alpha mask."""
    image = load_image(path, flags=cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        return None

    if image.ndim != 3 or image.shape[2] != 4:
        return None

    if image.shape[0] < 2 or image.shape[1] < 2:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    alpha = image[:, :, 3]
    mask = np.where(alpha > 0, 255, 0).astype(np.uint8)

    if not np.any(mask):
        return None

    return gray, mask


def _best_match(
    screenshot_gray: np.ndarray,
    template: tuple[np.ndarray, np.ndarray],
    roi_bounds: tuple[int, int, int, int],
    scales: tuple[float, ...],
) -> tuple[float | None, float | None]:
    """Return best score and scale, or (None, None) on invalid matching."""
    left, top, right, bottom = roi_bounds
    roi = screenshot_gray[top:bottom, left:right]

    if roi.size == 0:
        return None, None

    template_gray, template_mask = template
    best_score: float | None = None
    best_scale: float | None = None

    for scale in scales:
        width = int(round(template_gray.shape[1] * scale))
        height = int(round(template_gray.shape[0] * scale))

        if width < 2 or height < 2:
            continue

        if width > roi.shape[1] or height > roi.shape[0]:
            continue

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

        resized_gray = cv2.resize(
            template_gray, (width, height), interpolation=interpolation
        )
        resized_mask = cv2.resize(
            template_mask, (width, height), interpolation=cv2.INTER_NEAREST
        )

        if not np.any(resized_mask):
            continue

        try:
            result = cv2.matchTemplate(
                roi,
                resized_gray,
                cv2.TM_CCORR_NORMED,
                mask=resized_mask,
            )
        except cv2.error:
            continue

        finite = result[np.isfinite(result)]
        if finite.size == 0:
            continue

        score = float(np.max(finite))
        if best_score is None or score > best_score:
            best_score = score
            best_scale = scale

    return best_score, best_scale


def _best_opaque_match(
    screenshot_gray: np.ndarray,
    template_gray: np.ndarray,
    roi_bounds: tuple[int, int, int, int],
    scales: tuple[float, ...],
) -> tuple[float | None, float | None]:
    """Match a non-transparent template, such as the preparation countdown."""
    left, top, right, bottom = roi_bounds
    roi = screenshot_gray[top:bottom, left:right]
    if roi.size == 0:
        return None, None

    best_score: float | None = None
    best_scale: float | None = None
    for scale in scales:
        width = int(round(template_gray.shape[1] * scale))
        height = int(round(template_gray.shape[0] * scale))
        if width < 2 or height < 2 or width > roi.shape[1] or height > roi.shape[0]:
            continue

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(template_gray, (width, height), interpolation=interpolation)
        try:
            result = cv2.matchTemplate(roi, resized, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            continue
        finite = result[np.isfinite(result)]
        if finite.size == 0:
            continue
        score = float(np.max(finite))
        if best_score is None or score > best_score:
            best_score = score
            best_scale = scale

    return best_score, best_scale


def detect_builder_base_phase(
    screenshot: object,
    *,
    project_dir: str | Path,
) -> BuilderBasePhaseDetection:
    """Classify Phase 1, Phase 2, or UNKNOWN using independent visual signals.

    Phase 1 requires Builder Hall Gate + small-scale End Battle.
    Phase 2 requires the Builder Hall Gate to be absent + full-scale End Battle.
    The initial Phase 1 preparation screen may instead be confirmed by its
    countdown template plus at least three available Builder Hall troop cards.

    This function performs image analysis only. It never interacts with a device.
    """
    try:
        frame = load_image(screenshot)
        if frame is None or frame.size == 0:
            return _unknown("Screenshot could not be loaded.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            return _unknown("Screenshot has an unsupported image format.")

        height, width = frame.shape[:2]
        if (width, height) != _EXPECTED_SIZE:
            return _unknown(
                f"Unexpected screenshot dimensions: {width}x{height}; "
                "expected 1600x900."
            )

        root = Path(project_dir) / "assets" / "builder_base"
        attack_dir = root / "Attack"
        gate_template = _load_template(
            root / "Navigation" / "builder_hall_gate.png"
        )
        end_template = _load_template(
            attack_dir / "bb_end_battle.png"
        )
        countdown_template = load_image(
            attack_dir / "builder_battle_countdown.png",
            flags=cv2.IMREAD_GRAYSCALE,
        )

        if gate_template is None:
            return _unknown("Builder Hall Gate template is missing or invalid.")

        if end_template is None:
            return _unknown("End Battle template is missing or invalid.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        gate_score, _ = _best_match(
            gray, gate_template, _GATE_ROI, _GATE_SCALES
        )
        end_small_score, _ = _best_match(
            gray, end_template, _END_BATTLE_ROI, _END_SMALL_SCALES
        )
        end_large_score, _ = _best_match(
            gray, end_template, _END_BATTLE_ROI, _END_LARGE_SCALES
        )

        countdown_score: float | None = None
        available_troop_cards: int | None = None
        if countdown_template is not None and countdown_template.size:
            countdown_score, _ = _best_opaque_match(
                gray,
                countdown_template,
                _PREPARATION_COUNTDOWN_ROI,
                _PREPARATION_COUNTDOWN_SCALES,
            )
            if (
                countdown_score is not None
                and countdown_score >= _PREPARATION_COUNTDOWN_THRESHOLD
            ):
                try:
                    # Local import avoids a module cycle: card detection uses
                    # BuilderBasePhase for its screen-specific slot layout.
                    from vision.builder_base.builder_base_card_detection import (
                        detect_builder_base_cards,
                    )

                    cards = detect_builder_base_cards(
                        frame, BuilderBasePhase.PHASE1
                    )
                    if cards.valid:
                        available_troop_cards = sum(
                            card.available is True for card in cards.troops
                        )
                except Exception:
                    available_troop_cards = None

        if any(
            score is None
            for score in (
                gate_score,
                end_small_score,
                end_large_score,
            )
        ):
            return _unknown("One or more visual signals could not be evaluated.")

        phase1_match = (
            gate_score >= _GATE_THRESHOLD
            and end_small_score >= _END_SMALL_THRESHOLD
        )
        phase2_match = (
            gate_score < _GATE_THRESHOLD
            and end_large_score >= _END_LARGE_THRESHOLD
        )

        diagnostics = dict(
            gate_score=gate_score,
            end_battle_small_score=end_small_score,
            end_battle_large_score=end_large_score,
            preparation_countdown_score=countdown_score,
            available_troop_cards=available_troop_cards,
            phase1_signals_present=phase1_match,
        )

        preparation_match = (
            countdown_score is not None
            and countdown_score >= _PREPARATION_COUNTDOWN_THRESHOLD
            and available_troop_cards is not None
            and available_troop_cards >= _PREPARATION_MIN_AVAILABLE_TROOPS
        )

        if phase1_match and end_large_score >= _END_LARGE_THRESHOLD:
            return BuilderBasePhaseDetection(
                phase=BuilderBasePhase.UNKNOWN,
                reason="Conflicting Phase 1 gate and full-scale End Battle signals.",
                **diagnostics,
            )

        if phase2_match:
            return BuilderBasePhaseDetection(
                phase=BuilderBasePhase.PHASE2,
                reason="Builder Hall Gate absent and full-scale End Battle confirmed.",
                **diagnostics,
            )

        if phase1_match:
            return BuilderBasePhaseDetection(
                phase=BuilderBasePhase.PHASE1,
                reason="Builder Hall Gate and small-scale End Battle confirmed.",
                **diagnostics,
            )

        if preparation_match:
            return BuilderBasePhaseDetection(
                phase=BuilderBasePhase.PHASE1,
                reason=(
                    "Builder Base preparation countdown and "
                    f"{available_troop_cards} available troop cards confirmed."
                ),
                **diagnostics,
            )

        return BuilderBasePhaseDetection(
            phase=BuilderBasePhase.UNKNOWN,
            reason="Neither complete two-signal phase condition was satisfied.",
            **diagnostics,
        )

    except Exception as exc:
        return _unknown(
            "Unexpected error during Builder Base phase detection.",
            error=f"{type(exc).__name__}: {exc}",
        )
