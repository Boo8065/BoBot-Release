"""Pure offline runtime guards for Home Village attack orchestration.

This module intentionally contains no ADB, emulator, screenshot-capture, or tap code.
Callers must provide evidence from their own vision/action layer. Unknown or stale
state fails closed; command success alone never counts as game-action success.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str


def validate_template(
    template: object,
    *,
    min_width: int = 1,
    min_height: int = 1,
) -> GuardResult:
    """Reject absent, malformed, or empty image templates before matching."""
    if template is None:
        return GuardResult(False, "template is missing")
    shape = getattr(template, "shape", None)
    if not isinstance(shape, tuple) or len(shape) < 2:
        return GuardResult(False, "template has no valid image shape")
    try:
        height, width = int(shape[0]), int(shape[1])
    except (TypeError, ValueError, OverflowError):
        return GuardResult(False, "template dimensions are invalid")
    if height < min_height or width < min_width:
        return GuardResult(False, f"template is too small: {width}x{height}")
    return GuardResult(True, "template shape is valid")


def screenshot_is_fresh(
    captured_at: float,
    now: float,
    *,
    max_age_seconds: float = 1.0,
) -> GuardResult:
    """Require a finite, non-future capture timestamp within the age limit."""
    values = (captured_at, now, max_age_seconds)
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return GuardResult(False, "screenshot timestamp or age limit is invalid")
    if max_age_seconds < 0:
        return GuardResult(False, "maximum screenshot age cannot be negative")
    age = now - captured_at
    if age < 0:
        return GuardResult(False, "screenshot timestamp is in the future")
    if age > max_age_seconds:
        return GuardResult(False, f"screenshot is stale: age={age:.3f}s")
    return GuardResult(True, f"screenshot is fresh: age={age:.3f}s")


def classify_slot(scores: Mapping[str, float], *, threshold: float = 0.80,
                  min_margin: float = 0.08) -> tuple[str | None, str]:
    """Classify only when the best score clears threshold and is unambiguous."""
    if not scores:
        return None, "no candidate scores"
    if not (math.isfinite(threshold) and math.isfinite(min_margin)) or min_margin < 0:
        return None, "invalid classification thresholds"
    cleaned = []
    for name, score in scores.items():
        if not isinstance(name, str) or not name:
            return None, "candidate name is invalid"
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            return None, f"candidate score is invalid: {name}"
        cleaned.append((name, float(score)))
    ranked = sorted(cleaned, key=lambda pair: pair[1], reverse=True)
    best_name, best_score = ranked[0]
    if best_score < threshold:
        return None, f"best score {best_score:.3f} is below threshold {threshold:.3f}"
    if len(ranked) > 1 and best_score - ranked[1][1] < min_margin:
        return None, "candidate classification is ambiguous"
    return best_name, "candidate classification accepted"


def battle_state_guard(*, observed_state: str | None, expected_state: str,
                       screenshot_fresh: bool, evidence_verified: bool) -> GuardResult:
    """Require fresh, positively verified evidence for the expected state."""
    if not screenshot_fresh:
        return GuardResult(False, "cannot act on a stale screenshot")
    if not evidence_verified:
        return GuardResult(False, "battle-state evidence is not verified")
    if not observed_state or observed_state != expected_state:
        return GuardResult(
            False,
            f"expected state {expected_state!r}, "
            f"observed {observed_state!r}",
        )
    return GuardResult(True, f"state {expected_state!r} verified")


def action_succeeded(
    *,
    command_succeeded: bool,
    postcondition_verified: bool,
) -> GuardResult:
    """A transport/API success is insufficient without a verified postcondition."""
    if not command_succeeded:
        return GuardResult(False, "action command failed")
    if not postcondition_verified:
        return GuardResult(False, "action postcondition was not verified")
    return GuardResult(True, "action postcondition verified")


def may_continue_after_deployment(*, deployment_error: str | None) -> GuardResult:
    """Never continue to later actions (including speed-up) after an error."""
    if deployment_error:
        return GuardResult(
            False,
            f"deployment failed; abort sequence: {deployment_error}",
        )
    return GuardResult(True, "deployment completed without reported error")


def speedup_precondition(*, battle_verified: bool, screenshot_fresh: bool,
                         speed_button_verified: bool) -> GuardResult:
    """Require literal True evidence; this guard never performs a tap."""
    if screenshot_fresh is not True:
        return GuardResult(
            False,
            "speed-up blocked: screenshot freshness is not verified",
        )
    if battle_verified is not True:
        return GuardResult(False, "speed-up blocked: battle state is not verified")
    if speed_button_verified is not True:
        return GuardResult(False, "speed-up blocked: speed button is not verified")
    return GuardResult(
        True,
        "speed-up preconditions verified; postcondition still required",
    )
