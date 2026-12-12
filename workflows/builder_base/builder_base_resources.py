"""Bounded Builder Base resource marker collection step."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable, Protocol

from core.device.device_safety import require_device_interaction_enabled
from core.runtime.human_timing import human_pause, timing_range_from_env
from core.runtime.lifecycle import WorkflowCancelled
from vision.builder_base.builder_base_resource_detection import (
    BuilderBaseResourceTarget,
    detect_builder_base_resource_markers,
    select_builder_base_collection_targets,
)
from vision.builder_base.builder_base_resource_hud import read_builder_base_resource_hud
from workflows.builder_base.builder_base_navigation import detect_builder_base_home


class TapCallback(Protocol):
    def __call__(self, x: int, y: int) -> object: ...


@dataclass(frozen=True)
class BuilderBaseResourceCollectionResult:
    status: str
    completed: bool
    executed_taps: int
    tapped_resources: tuple[str, ...]
    targets: tuple[BuilderBaseResourceTarget, ...]
    reason: str = ""


@dataclass(frozen=True)
class BuilderBaseResourceGateResult:
    all_full: bool | None
    reliable: bool
    collection: BuilderBaseResourceCollectionResult | None
    reason: str


def collect_builder_base_resources(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: TapCallback,
    project_dir,
    cancel_check: Callable[[], bool] | None = None,
    logger=None,
    detector: Callable = detect_builder_base_resource_markers,
    home_detector: Callable = detect_builder_base_home,
    pause_fn: Callable[..., float] = human_pause,
    timing_range_fn: Callable[..., tuple[float, float]] = timing_range_from_env,
) -> BuilderBaseResourceCollectionResult:
    """Verify Builder Base home, then tap at most one fresh marker per type.

    The same screenshot supplies both home verification and marker detection.
    The plan is fully validated before its first action. Actions are never
    retried; an error after a tap returns a partial result.
    """
    log = logger or logging.getLogger(__name__)

    def check_cancelled() -> None:
        if cancel_check is not None and cancel_check():
            raise WorkflowCancelled("Builder Base resource collection cancelled")

    def finish(status, completed, tapped, targets, reason=""):
        return BuilderBaseResourceCollectionResult(
            status=status,
            completed=completed,
            executed_taps=len(tapped),
            tapped_resources=tuple(tapped),
            targets=tuple(targets),
            reason=reason,
        )

    tapped: list[str] = []
    targets: tuple[BuilderBaseResourceTarget, ...] = ()
    try:
        check_cancelled()
        frame = capture_frame_fn(5.0)
        home = home_detector(frame, project_dir=project_dir)
        if getattr(home, "state", None) != "BUILDER_BASE_HOME":
            reason = (
                "Builder Base home was not positively verified; "
                f"collection skipped ({getattr(home, 'reason', 'unknown')})."
            )
            log.warning("[BB COLLECTION] %s", reason)
            return finish("NOT_VERIFIED", False, tapped, targets, reason)

        detection = detector(frame, project_dir=project_dir)
        targets = select_builder_base_collection_targets(detection)
        for note in detection.notes:
            log.info("[BB COLLECTION] %s", note)

        if not targets:
            reason = "No Builder Base Gold, Elixir, or Gem markers detected."
            log.info("[BB COLLECTION] %s", reason)
            return finish("NO_TARGETS", True, tapped, targets, reason)

        occupied: set[tuple[int, int]] = set()
        for target in targets:
            x, y = target.tap_point
            if not (0 <= x < 1600 and 0 <= y < 900):
                reason = f"Invalid {target.resource} tap point {(x, y)}."
                return finish("PLAN_REJECTED", False, tapped, targets, reason)
            if (x, y) in occupied:
                reason = f"Duplicate Builder Base tap point {(x, y)}."
                return finish("PLAN_REJECTED", False, tapped, targets, reason)
            occupied.add((x, y))

        check_cancelled()
        require_device_interaction_enabled("Builder Base resource collection")
        first_min, first_max = timing_range_fn(
            "BOBOT_COLLECTION_INITIAL_PAUSE", 1.5, 3.0
        )
        pause_fn(
            "before first Builder Base collection tap",
            min_seconds=first_min,
            max_seconds=first_max,
            log=log.info,
            cancel_check=cancel_check,
        )

        for index, target in enumerate(targets):
            check_cancelled()
            require_device_interaction_enabled(
                f"Builder Base {target.resource} collection tap"
            )
            x, y = target.tap_point
            log.info(
                "[BB COLLECTION] Tapping %s marker at (%d, %d), score=%.3f",
                target.resource,
                x,
                y,
                target.score,
            )
            tap(x, y)
            tapped.append(target.resource)
            check_cancelled()

            if index < len(targets) - 1:
                low, high = timing_range_fn(
                    "BOBOT_COLLECTION_BETWEEN_TAPS", 2.0, 4.0
                )
                pause_fn(
                    f"between Builder Base collection taps ({target.resource})",
                    min_seconds=low,
                    max_seconds=high,
                    log=log.info,
                    cancel_check=cancel_check,
                )

        log.info(
            "[BB COLLECTION] Completed %d tap(s): %s",
            len(tapped),
            ", ".join(tapped),
        )
        return finish("COMPLETED", True, tapped, targets)

    except WorkflowCancelled:
        raise
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log.exception("[BB COLLECTION] Stopped after %d tap(s): %s", len(tapped), reason)
        return finish("INCOMPLETE" if tapped else "FAILED", False, tapped, targets, reason)


def evaluate_builder_base_resource_fullness(hud) -> tuple[bool | None, str]:
    """Determine whether both bars are full using only reliable readings.

    One reliably NOT_FULL bar is sufficient to prove that both bars are not
    full. A reliable all-full result requires positive confirmation from both.
    """
    resources = getattr(hud, "resources", None)
    if not isinstance(resources, dict):
        return None, "Builder Base HUD resource readings are unavailable."

    readings = {}
    uncertain = []
    for resource in ("gold", "elixir"):
        reading = resources.get(resource)
        bar = getattr(reading, "bar", None) if reading is not None else None
        if bar is None:
            uncertain.append(f"{resource} bar reading is missing")
            continue

        status = getattr(bar, "status", None)
        ratio = getattr(bar, "fill_ratio", None)
        confidence = getattr(bar, "confidence", None)
        if status not in {"FULL", "NOT_FULL"}:
            uncertain.append(f"{resource} bar status is unknown ({status!r})")
            continue
        if (
            not isinstance(ratio, (int, float))
            or isinstance(ratio, bool)
            or not math.isfinite(ratio)
            or not 0.0 <= ratio <= 1.0
        ):
            uncertain.append(f"{resource} bar fill ratio is invalid")
            continue
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not math.isfinite(confidence)
            or confidence <= 0.0
        ):
            uncertain.append(f"{resource} bar confidence is insufficient")
            continue
        readings[resource] = status

    if "NOT_FULL" in readings.values():
        return False, "At least one Builder Base resource bar is reliably NOT_FULL."

    if len(readings) == 2 and all(status == "FULL" for status in readings.values()):
        return True, "Builder Base Gold and Elixir are both confirmed FULL."

    detail = "; ".join(uncertain) or "Both bars were not confirmed FULL."
    return None, detail


def collect_and_check_builder_base_resources(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: TapCallback,
    project_dir,
    checkpoint: str,
    cancel_check: Callable[[], bool] | None = None,
    logger=None,
) -> BuilderBaseResourceGateResult:
    """Collect current markers, then read a fresh, verified Builder Base HUD."""
    log = logger or logging.getLogger(__name__)
    collection = collect_builder_base_resources(
        capture_frame_fn=capture_frame_fn,
        tap=tap,
        project_dir=project_dir,
        cancel_check=cancel_check,
        logger=log,
    )
    log.info("[BB RESOURCES] checkpoint=%s collection=%s", checkpoint, collection.status)
    if collection.status not in {"COMPLETED", "NO_TARGETS"}:
        return BuilderBaseResourceGateResult(
            all_full=None,
            reliable=False,
            collection=collection,
            reason=(
                "Builder Base resource collection did not complete safely: "
                f"{collection.reason or collection.status}"
            ),
        )

    if cancel_check is not None and cancel_check():
        raise WorkflowCancelled("Cancelled before Builder Base resource HUD read")

    try:
        frame = capture_frame_fn(5.0)
        home = detect_builder_base_home(frame, project_dir=project_dir)
        if getattr(home, "state", None) != "BUILDER_BASE_HOME":
            return BuilderBaseResourceGateResult(
                all_full=None,
                reliable=False,
                collection=collection,
                reason=(
                    "Builder Base home was not verified for the post-collection "
                    f"HUD read: {getattr(home, 'reason', 'unknown')}"
                ),
            )

        hud = read_builder_base_resource_hud(frame)
        all_full, reason = evaluate_builder_base_resource_fullness(hud)
        for resource in ("gold", "elixir"):
            reading = hud.resources[resource]
            log.info(
                "[BB RESOURCES] %s amount=%s fill=%s status=%s confidence=%.3f",
                resource.upper(),
                reading.amount,
                reading.bar.fill_ratio,
                reading.bar.status,
                reading.bar.confidence,
            )
        log.info(
            "[BB RESOURCES] checkpoint=%s all_full=%s reliable=%s reason=%s",
            checkpoint,
            all_full,
            all_full is not None,
            reason,
        )
        return BuilderBaseResourceGateResult(
            all_full=all_full,
            reliable=all_full is not None,
            collection=collection,
            reason=reason,
        )
    except WorkflowCancelled:
        raise
    except Exception as exc:
        reason = f"Builder Base resource HUD read failed: {type(exc).__name__}: {exc}"
        log.exception("[BB RESOURCES] %s", reason)
        return BuilderBaseResourceGateResult(
            all_full=None,
            reliable=False,
            collection=collection,
            reason=reason,
        )
