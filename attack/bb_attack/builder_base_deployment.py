"""One-shot, safety-gated Builder Base troop deployment."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

from core.device.device_safety import require_device_interaction_enabled
from vision.builder_base.builder_base_phase_detection import BuilderBasePhase
from vision.builder_base.builder_base_phase_verification import (
    BuilderBasePhaseVerification,
)
from attack.bb_attack.builder_base_card_scan import (
    BuilderBaseStableCardScan,
    scan_builder_base_cards_stable,
)


SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 900

HERO_SLOT = (160, 805)
HERO_DEPLOY_POINT = (1070, 239)

DROP_POINTS_PER_AREA = 12

PHASE1_TROOP_SLOTS = (
    (305, 805),
    (430, 805),
    (555, 805),
    (680, 805),
    (805, 805),
    (930, 805),
)

PHASE1_DROP_ZONES = {
    "upper_left": (
        (540, 181), (549, 174), (555, 170), (571, 158),
        (586, 147), (593, 142), (611, 128), (617, 123),
        (635, 110), (643, 104), (653, 97), (663, 90),
    ),
    "upper_right": (
        (1018, 141), (1025, 148), (1039, 158), (1045, 164),
        (1062, 178), (1074, 187), (1090, 200), (1095, 204),
        (1111, 217), (1122, 227), (1133, 235), (1143, 244),
    ),
}

# Legacy fixed points remain available when a caller explicitly leaves
# randomized drop zones disabled (for compatibility with focused callers).
PHASE1_DEPLOY_POINTS = (
    (1085, 249), (1100, 259), (1115, 269),
    (1130, 279), (1145, 289), (1160, 299),
)

PHASE2_TROOP_SLOTS = PHASE1_TROOP_SLOTS + (
    (1055, 805),
    (1180, 805),
)

PHASE2_DROP_ZONES = {
    "upper_left": (
        (496, 179), (507, 170), (515, 164), (525, 156),
        (542, 142), (547, 138), (565, 124), (580, 112),
        (588, 106), (599, 96), (608, 89), (618, 81),
    ),
    "upper_right": (
        (1052, 94), (1060, 101), (1067, 106), (1086, 120),
        (1095, 127), (1115, 142), (1126, 150), (1134, 157),
        (1151, 169), (1158, 175), (1175, 187), (1183, 194),
    ),
}

PHASE2_DEPLOY_POINT = (1085, 249)

PHASE1_ZERO_TROOP_RESCAN_WAIT = 0.55
DEPLOY_PRE_TAP_WAIT = 0.14
PHASE1_POST_TAP_WAIT = 0.15
PHASE2_POST_TAP_WAIT = 0.035


@dataclass(frozen=True)
class BuilderBaseDeploymentResult:
    phase: BuilderBasePhase
    status: str
    stage: str
    hero_deployed: bool
    troops_deployed: int
    attempted_taps: int
    successful_taps: int
    scan: BuilderBaseStableCardScan | None
    reason: str


def _cancelled(
    cancel_check: Callable[[], bool] | None,
) -> bool:
    if cancel_check is None:
        return False

    try:
        return bool(cancel_check())
    except Exception:
        return True


def _valid_coordinate(coordinate: object) -> bool:
    return (
        isinstance(coordinate, tuple)
        and len(coordinate) == 2
        and all(type(value) is int for value in coordinate)
        and 0 <= coordinate[0] < SCREEN_WIDTH
        and 0 <= coordinate[1] < SCREEN_HEIGHT
    )


def _wait_interruptibly(
    seconds: float,
    *,
    cancel_check: Callable[[], bool] | None,
    sleep: Callable[[float], None],
) -> bool:
    deadline = time.monotonic() + max(0.0, seconds)

    while time.monotonic() < deadline:
        if _cancelled(cancel_check):
            return False

        remaining = deadline - time.monotonic()

        try:
            sleep(min(0.05, remaining))
        except Exception:
            return False

    return not _cancelled(cancel_check)



def _scan_validation_error(
    scan: object,
    phase: BuilderBasePhase,
) -> str | None:
    """Validate a successful stable card scan before deployment decisions."""
    if not isinstance(scan, BuilderBaseStableCardScan):
        return "Card scanner returned an unexpected result type."
    if scan.phase != phase:
        return "Card scan phase does not match the verified battle phase."
    if type(scan.valid) is not bool:
        return "Card scan validity flag is not Boolean."
    if not scan.valid:
        return None

    expected_slots = 6 if phase == BuilderBasePhase.PHASE1 else 8
    if type(scan.frames_captured) is not int or scan.frames_captured != 3:
        return "Successful card scan did not capture exactly three frames."
    if type(scan.hero_available) is not bool:
        return "Card scan returned an invalid hero availability value."
    if not isinstance(scan.troop_availability, tuple):
        return "Card scan troop availability must be a tuple."
    if len(scan.troop_availability) != expected_slots:
        return "Card scan returned an unexpected number of troop slots."
    if any(type(value) is not bool for value in scan.troop_availability):
        return "Card scan returned a non-Boolean troop availability value."
    if scan.troop_states:
        if len(scan.troop_states) != expected_slots:
            return "Army-bar reader returned an unexpected number of slot states."
        allowed_states = (
            {"active", "unavailable"}
            if phase == BuilderBasePhase.PHASE1
            else {"active", "depleted"}
        )
        for available, state in zip(scan.troop_availability, scan.troop_states):
            if state not in allowed_states:
                return "Army-bar reader returned an invalid phase-specific slot state."
            if (state == "active") is not available:
                return "Army-bar slot state conflicts with its availability flag."
    return None

def deploy_builder_base_troops(
    *,
    phase_verification: BuilderBasePhaseVerification,
    capture_frame_fn: Callable[[float], object],
    tap: Callable[[int, int], object],
    detector: Callable | None = None,
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
    use_random_drop_zones: bool = False,
) -> BuilderBaseDeploymentResult:
    """Deploy available Builder Base cards once, using an already verified phase.

    Every device tap is preceded by cancellation and safety checks. A tap
    returning False/None or raising an exception is treated as indeterminate.
    No uncertain tap is retried.
    """

    phase = BuilderBasePhase.UNKNOWN
    scan = None
    attempted_taps = 0
    successful_taps = 0
    tap_sequence = 0
    hero_deployed = False
    troops_deployed = 0

    def emit(message: str) -> None:
        if logger is None:
            return
        try:
            logger.info(message)
        except Exception:
            pass

    def result(
        status: str,
        stage: str,
        reason: str,
    ) -> BuilderBaseDeploymentResult:
        return BuilderBaseDeploymentResult(
            phase=phase,
            status=status,
            stage=stage,
            hero_deployed=hero_deployed,
            troops_deployed=troops_deployed,
            attempted_taps=attempted_taps,
            successful_taps=successful_taps,
            scan=scan,
            reason=reason,
        )

    # A bare enum is not sufficient authorization to deploy.
    if not isinstance(
        phase_verification,
        BuilderBasePhaseVerification,
    ):
        return result(
            "failed",
            "phase_authorization",
            "A BuilderBasePhaseVerification result is required.",
        )

    phase = phase_verification.phase

    if (
        phase not in (BuilderBasePhase.PHASE1, BuilderBasePhase.PHASE2)
        or phase_verification.last_detected_phase != phase
        or phase_verification.attempts < 2
    ):
        return result(
            "failed",
            "phase_authorization",
            "Phase verification is incomplete or inconsistent.",
        )

    if not callable(capture_frame_fn) or not callable(tap):
        return result(
            "failed",
            "validation",
            "Capture and tap callbacks must be callable.",
        )

    if detector is not None and not callable(detector):
        return result(
            "failed",
            "validation",
            "Detector must be callable when supplied.",
        )

    if _cancelled(cancel_check):
        return result(
            "cancelled",
            "startup",
            "Deployment cancelled before scanning.",
        )

    emit(f"[BB DEPLOY] Scanning cards for {phase.value}")

    scan_kwargs = {
        "phase": phase,
        "capture_frame_fn": capture_frame_fn,
        "cancel_check": cancel_check,
        "sleep": sleep,
    }

    if detector is not None:
        scan_kwargs["detector"] = detector

    try:
        scan = scan_builder_base_cards_stable(**scan_kwargs)
    except Exception as exc:
        return result(
            "failed",
            "initial_card_scan",
            f"Card scan raised an exception: {type(exc).__name__}: {exc}",
        )

    validation_error = _scan_validation_error(scan, phase)
    if validation_error:
        return result("failed", "initial_card_scan", validation_error)

    if not scan.valid:
        status = (
            "cancelled"
            if _cancelled(cancel_check)
            else "failed"
        )
        return result(
            status,
            "initial_card_scan",
            scan.reason,
        )

    troop_count = sum(scan.troop_availability)

    if troop_count == 0 and phase == BuilderBasePhase.PHASE1:
        emit("[BB DEPLOY] No Phase 1 troops available; waiting once to rescan")

        if not _wait_interruptibly(
            PHASE1_ZERO_TROOP_RESCAN_WAIT,
            cancel_check=cancel_check,
            sleep=sleep,
        ):
            return result(
                "cancelled",
                "zero_troop_wait",
                "Cancelled before the one permitted Phase 1 rescan.",
            )

        try:
            scan = scan_builder_base_cards_stable(**scan_kwargs)
        except Exception as exc:
            return result(
                "failed",
                "zero_troop_rescan",
                f"Card rescan raised an exception: {type(exc).__name__}: {exc}",
            )

        validation_error = _scan_validation_error(scan, phase)
        if validation_error:
            return result("failed", "zero_troop_rescan", validation_error)

        if not scan.valid:
            status = (
                "cancelled"
                if _cancelled(cancel_check)
                else "failed"
            )
            return result(
                status,
                "zero_troop_rescan",
                scan.reason,
            )

        troop_count = sum(scan.troop_availability)

    if troop_count == 0:
        return result(
            "failed",
            "troop_availability",
            "No available troop cards; refusing to deploy.",
        )

    selected_drop_points = None
    if use_random_drop_zones:
        drop_zones = (
            PHASE1_DROP_ZONES
            if phase == BuilderBasePhase.PHASE1
            else PHASE2_DROP_ZONES
        )
        area_name = random.choice(tuple(drop_zones))
        planned_drop_count = troop_count + int(scan.hero_available)
        selected_drop_points = iter(
            random.sample(
                drop_zones[area_name],
                k=planned_drop_count,
            )
        )
        emit(
            f"[BB DEPLOY] Random drop area phase={phase.value} "
            f"area={area_name} candidates={DROP_POINTS_PER_AREA} "
            f"planned_drops={planned_drop_count}"
        )

    def perform_tap(
        coordinate: tuple[int, int],
        operation: str,
    ) -> tuple[bool, str]:
        nonlocal attempted_taps, successful_taps, tap_sequence

        if not _valid_coordinate(coordinate):
            return False, f"Invalid tap coordinate for {operation}."

        if _cancelled(cancel_check):
            return False, f"Cancelled before {operation}."

        try:
            require_device_interaction_enabled(operation)
        except Exception as exc:
            return False, f"Device safety gate refused {operation}: {exc}"

        # Record the attempt before calling the device callback.
        attempted_taps += 1
        tap_sequence += 1
        sequence = tap_sequence

        try:
            tap_result = tap(*coordinate)
        except Exception as exc:
            reason = (
                f"Indeterminate tap outcome for {operation}; "
                f"no retry: {type(exc).__name__}: {exc}"
            )
            emit(
                f"[BB TAP] phase={phase.value} seq={sequence} "
                f"action={operation!r} point={coordinate} "
                f"result=INDETERMINATE game_registration=unverified "
                f"reason={type(exc).__name__}: {exc}"
            )
            return False, reason

        if tap_result is False or tap_result is None:
            reason = (
                f"Indeterminate tap outcome for {operation}; no retry."
            )
            emit(
                f"[BB TAP] phase={phase.value} seq={sequence} "
                f"action={operation!r} point={coordinate} "
                "result=INDETERMINATE game_registration=unverified "
                "reason=device callback returned no positive acknowledgement"
            )
            return False, reason

        successful_taps += 1
        emit(
            f"[BB TAP] phase={phase.value} seq={sequence} "
            f"action={operation!r} point={coordinate} "
            "result=ADB_ACCEPTED game_registration=unverified"
        )
        return True, ""

    def tap_failure(stage: str, reason: str):
        status = (
            "indeterminate"
            if attempted_taps > successful_taps
            else "cancelled"
            if _cancelled(cancel_check) and attempted_taps == 0
            else "failed"
        )

        # Once any earlier tap succeeded, cancellation or a later refusal
        # leaves a partially changed battle state requiring inspection.
        if attempted_taps > 0 and status != "indeterminate":
            status = "indeterminate"

        return result(status, stage, reason)

    emit(
        f"[BB DEPLOY] {troop_count} available troop cards; "
        f"hero_available={scan.hero_available}"
    )
    if scan.troop_states:
        active_slots = [
            str(index)
            for index, state in enumerate(scan.troop_states, start=1)
            if state == "active"
        ]
        other_slots = [
            f"{index}:{state}"
            for index, state in enumerate(scan.troop_states, start=1)
            if state != "active"
        ]
        emit(
            "[BB DEPLOY] Army bar read: active="
            f"{','.join(active_slots) or 'none'}; "
            f"skipped={','.join(other_slots) or 'none'}"
        )

    # Deploy the hero only after troop availability has been established.
    if scan.hero_available:
        if not _wait_interruptibly(
            DEPLOY_PRE_TAP_WAIT,
            cancel_check=cancel_check,
            sleep=sleep,
        ):
            return tap_failure(
                "hero_selection",
                "Cancelled before hero selection.",
            )

        ok, reason = perform_tap(HERO_SLOT, "Builder Base hero selection")
        if not ok:
            return tap_failure("hero_selection", reason)

        if not _wait_interruptibly(
            PHASE1_POST_TAP_WAIT,
            cancel_check=cancel_check,
            sleep=sleep,
        ):
            return tap_failure(
                "hero_deployment",
                "Cancelled after hero selection; battlefield tap not attempted.",
            )

        ok, reason = perform_tap(
            (
                next(selected_drop_points)
                if selected_drop_points is not None
                else HERO_DEPLOY_POINT
            ),
            "Builder Base hero deployment",
        )
        if not ok:
            return tap_failure("hero_deployment", reason)

        hero_deployed = True

    troop_slots = (
        PHASE1_TROOP_SLOTS
        if phase == BuilderBasePhase.PHASE1
        else PHASE2_TROOP_SLOTS
    )

    for index, available in enumerate(scan.troop_availability):
        if not available:
            continue

        if not _wait_interruptibly(
            DEPLOY_PRE_TAP_WAIT,
            cancel_check=cancel_check,
            sleep=sleep,
        ):
            return tap_failure(
                "troop_selection",
                f"Cancelled before selecting troop slot {index + 1}.",
            )

        ok, reason = perform_tap(
            troop_slots[index],
            f"Builder Base troop selection slot {index + 1}",
        )
        if not ok:
            return tap_failure("troop_selection", reason)

        post_wait = (
            PHASE1_POST_TAP_WAIT
            if phase == BuilderBasePhase.PHASE1
            else PHASE2_POST_TAP_WAIT
        )

        if not _wait_interruptibly(
            post_wait,
            cancel_check=cancel_check,
            sleep=sleep,
        ):
            return tap_failure(
                "troop_deployment",
                f"Cancelled after selecting troop slot {index + 1}; "
                "battlefield tap not attempted.",
            )

        if selected_drop_points is not None:
            deploy_point = next(selected_drop_points)
        elif phase == BuilderBasePhase.PHASE1:
            deploy_point = PHASE1_DEPLOY_POINTS[index]
        else:
            deploy_point = PHASE2_DEPLOY_POINT

        ok, reason = perform_tap(
            deploy_point,
            f"Builder Base troop deployment slot {index + 1}",
        )
        if not ok:
            return tap_failure("troop_deployment", reason)

        troops_deployed += 1

    if troops_deployed == 0:
        return result(
            "indeterminate" if hero_deployed else "failed",
            "deployment_complete",
            "No troop deployment was completed.",
        )

    emit(
        f"[BB DEPLOY] Completed: troops={troops_deployed}, "
        f"hero={hero_deployed}, taps={successful_taps}"
    )

    return result(
        "completed",
        "deployment_complete",
        "Available troop cards were selected and deployed once each.",
    )
