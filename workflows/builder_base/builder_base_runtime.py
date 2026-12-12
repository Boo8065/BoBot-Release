"""Runtime adapters for the verified Builder Base visit workflow."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from vision.builder_base.builder_base_phase_detection import BuilderBasePhase
from vision.builder_base.builder_base_phase_verification import (
    BuilderBasePhaseVerification,
)
from vision.builder_base.builder_base_speed_up import detect_builder_base_speed_up
from workflows.builder_base.builder_base_workflow import BuilderBaseAttackResult


RESULT_TIMEOUT_SECONDS = 180.0
RESULT_POLL_INTERVAL_SECONDS = 1.0
PHASE1_ZOOM_SETTLE_SECONDS = 2.0
NEXT_STAGE_TIMEOUT_SECONDS = 180.0


@dataclass(frozen=True)
class BuilderBaseNextStageResult:
    phase_verification: BuilderBasePhaseVerification | None
    result_verified: bool
    reason: str


def tap_builder_base_speed_up(
    frame, phase, *, project_dir, tap, cancel_check, logger,
) -> bool:
    """Tap a positively identified 1x button after checking cancellation."""
    button = detect_builder_base_speed_up(frame, project_dir=project_dir)
    if button is None or button.center is None:
        return False
    if cancel_check is not None and cancel_check():
        return False
    tap(*button.center)
    logger.info(
        "[BB SPEED UP] %s tapped once at %s (score=%.3f).",
        phase.name, button.center, button.score,
    )
    return True


def _prepare_builder_base_camera(
    *,
    zoom_out: Callable[[], object],
    phase_label: str,
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    logger=None,
) -> None:
    """Zoom out before a Builder Base phase deployment."""
    for index in range(3):
        if cancel_check is not None and cancel_check():
            raise InterruptedError(
                f"Cancelled during Builder Base {phase_label} camera preparation."
            )
        zoom_out()
        if index < 2:
            sleep(PHASE1_ZOOM_SETTLE_SECONDS)
    if logger is not None:
        logger.info(
            "[BB %s] Sent three vertical pinch commands with %.1fs settle time; "
            "camera zoom level was not verified",
            phase_label,
            PHASE1_ZOOM_SETTLE_SECONDS,
        )


def prepare_builder_base_phase1_camera(
    *,
    zoom_out: Callable[[], object],
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    logger=None,
) -> None:
    """Prepare the Phase 1 camera before troop deployment."""
    _prepare_builder_base_camera(
        zoom_out=zoom_out,
        phase_label="PHASE 1",
        cancel_check=cancel_check,
        sleep=sleep,
        logger=logger,
    )


def prepare_builder_base_phase2_camera(
    *,
    zoom_out: Callable[[], object],
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    logger=None,
) -> None:
    """Prepare the Phase 2 camera before troop deployment."""
    _prepare_builder_base_camera(
        zoom_out=zoom_out,
        phase_label="PHASE 2",
        cancel_check=cancel_check,
        sleep=sleep,
        logger=logger,
    )


def should_run_builder_base(farming_result: object) -> bool:
    """Builder Base starts only after a safe, successful Home Base run."""
    return (
        farming_result is not None
        and getattr(farming_result, "completed", False) is True
        and getattr(farming_result, "safety_stopped", True) is False
    )


def wait_for_builder_base_result(
    *,
    capture_frame_fn: Callable[[float], object],
    detect_result: Callable[[object], object],
    speed_up_fn: Callable[[object, BuilderBasePhase], bool] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    timeout_seconds: float = RESULT_TIMEOUT_SECONDS,
    poll_interval_seconds: float = RESULT_POLL_INTERVAL_SECONDS,
) -> tuple[bool, str]:
    """Require two consecutive fresh result detections within a deadline."""
    if timeout_seconds <= 0 or poll_interval_seconds <= 0:
        return False, "Result monitor timeout and poll interval must be positive."

    deadline = time.monotonic() + timeout_seconds
    consecutive = 0
    last_reason = "Builder Base result screen was not detected."
    speed_up_tapped = False

    while time.monotonic() < deadline:
        if cancel_check is not None and cancel_check():
            return False, "Builder Base result monitoring was cancelled."

        remaining = deadline - time.monotonic()
        active_frame = None
        try:
            frame = capture_frame_fn(max(0.1, min(5.0, remaining)))
            if frame is None:
                consecutive = 0
                last_reason = "Screenshot capture returned no frame."
            else:
                detection = detect_result(frame)
                if getattr(detection, "state", None) == "BUILDER_BATTLE_RESULT":
                    consecutive += 1
                    last_reason = getattr(detection, "reason", "Result detected.")
                    if consecutive >= 2:
                        return True, last_reason
                else:
                    consecutive = 0
                    active_frame = frame
                    last_reason = getattr(
                        detection, "reason", "Builder Base result not detected."
                    )
        except Exception as exc:
            consecutive = 0
            last_reason = f"Result capture or detection failed: {type(exc).__name__}: {exc}"

        if (
            speed_up_fn is not None
            and not speed_up_tapped
            and active_frame is not None
            and time.monotonic() < deadline
        ):
            speed_up_tapped = speed_up_fn(active_frame, BuilderBasePhase.PHASE2)

        remaining = deadline - time.monotonic()
        if remaining > 0:
            if cancel_check is not None and cancel_check():
                return False, "Builder Base result monitoring was cancelled."
            sleep(min(poll_interval_seconds, remaining))

    return False, last_reason


def wait_for_builder_base_next_stage(
    *,
    capture_frame_fn: Callable[[float], object],
    detect_phase: Callable[[object], object],
    detect_result: Callable[[object], object],
    speed_up_fn: Callable[[object, BuilderBasePhase], bool] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    timeout_seconds: float = NEXT_STAGE_TIMEOUT_SECONDS,
    poll_interval_seconds: float = RESULT_POLL_INTERVAL_SECONDS,
    logger=None,
) -> BuilderBaseNextStageResult:
    """Wait for verified Phase 2 or a verified result after Phase 1."""
    if timeout_seconds <= 0 or poll_interval_seconds <= 0:
        return BuilderBaseNextStageResult(
            None, False, "Next-stage timeout and poll interval must be positive."
        )
    if not callable(capture_frame_fn) or not callable(detect_phase) or not callable(detect_result):
        return BuilderBaseNextStageResult(
            None, False, "Next-stage capture and detector callbacks must be callable."
        )

    started = time.monotonic()
    deadline = started + timeout_seconds
    attempts = 0
    phase2_consecutive = 0
    result_consecutive = 0
    last_detection = None
    last_reason = "Phase 2 or the battle result was not detected."
    last_logged_state = None
    speed_up_tapped = False

    def emit(message: str) -> None:
        if logger is None:
            return
        try:
            logger.info(message)
        except Exception:
            pass

    while time.monotonic() < deadline:
        if cancel_check is not None:
            try:
                if cancel_check():
                    return BuilderBaseNextStageResult(
                        None, False, "Waiting for the next Builder Base stage was cancelled."
                    )
            except Exception as exc:
                return BuilderBaseNextStageResult(
                    None, False,
                    f"Cancellation check failed: {type(exc).__name__}: {exc}",
                )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        attempts += 1

        try:
            frame = capture_frame_fn(max(0.1, min(5.0, remaining)))
            if frame is None:
                raise RuntimeError("Screenshot capture returned no frame.")
            phase_detection = detect_phase(frame)
            detected_phase = getattr(phase_detection, "phase", None)
            if not isinstance(detected_phase, BuilderBasePhase):
                raise TypeError("Phase detector returned an invalid phase value.")
            result_detection = detect_result(frame)
        except Exception as exc:
            phase2_consecutive = 0
            result_consecutive = 0
            last_reason = (
                f"Next-stage capture or detection failed: "
                f"{type(exc).__name__}: {exc}"
            )
        else:
            last_detection = phase_detection
            if detected_phase == BuilderBasePhase.PHASE2:
                phase2_consecutive += 1
                last_reason = getattr(
                    phase_detection, "reason", "Phase 2 detected."
                )
            else:
                phase2_consecutive = 0

            if getattr(result_detection, "state", None) == "BUILDER_BATTLE_RESULT":
                result_consecutive += 1
                last_reason = getattr(
                    result_detection, "reason", "Battle result detected."
                )
            else:
                result_consecutive = 0

            observed_state = (
                "BUILDER_BATTLE_RESULT"
                if result_consecutive
                else detected_phase.value
            )
            if observed_state != last_logged_state:
                emit(
                    f"[BB NEXT STAGE] attempt={attempts} "
                    f"detected={observed_state} "
                    f"reason={last_reason}"
                )
                last_logged_state = observed_state

            if phase2_consecutive >= 2:
                verification = BuilderBasePhaseVerification(
                    phase=BuilderBasePhase.PHASE2,
                    attempts=attempts,
                    last_detected_phase=BuilderBasePhase.PHASE2,
                    reason="Phase 2 confirmed on two consecutive fresh screenshots.",
                    elapsed_seconds=time.monotonic() - started,
                    last_detection=last_detection,
                )
                return BuilderBaseNextStageResult(
                    verification,
                    False,
                    verification.reason,
                )

            if result_consecutive >= 2:
                return BuilderBaseNextStageResult(
                    None,
                    True,
                    "Battle result confirmed before a Phase 2 battlefield appeared.",
                )

            if (
                speed_up_fn is not None
                and not speed_up_tapped
                and not phase2_consecutive
                and not result_consecutive
                and time.monotonic() < deadline
                and (
                    detected_phase == BuilderBasePhase.PHASE1
                    or getattr(phase_detection, "phase1_signals_present", False) is True
                )
            ):
                speed_up_tapped = speed_up_fn(frame, BuilderBasePhase.PHASE1)

        remaining = deadline - time.monotonic()
        if remaining > 0:
            if cancel_check is not None:
                try:
                    if cancel_check():
                        return BuilderBaseNextStageResult(
                            None, False,
                            "Waiting for the next Builder Base stage was cancelled.",
                        )
                except Exception as exc:
                    return BuilderBaseNextStageResult(
                        None, False,
                        f"Cancellation check failed: {type(exc).__name__}: {exc}",
                    )
            sleep(min(poll_interval_seconds, remaining))

    emit(f"[BB NEXT STAGE] Verification timed out: {last_reason}")
    return BuilderBaseNextStageResult(
        None,
        False,
        last_reason or "Timed out before Phase 2 or a result was verified.",
    )


def run_builder_base_attack_step(
    attack_number: int,
    *,
    progress_callback: Callable[..., object],
    enter_battle: Callable[[], object],
    verify_phase: Callable[[], object],
    prepare_phase1: Callable[[], object] | None = None,
    prepare_phase2: Callable[[], object] | None = None,
    deploy_troops: Callable[[object], object],
    wait_for_phase2: Callable[[], BuilderBaseNextStageResult] | None = None,
    capture_frame_fn: Callable[[float], object],
    detect_result: Callable[[object], object],
    speed_up_fn: Callable[[object, BuilderBasePhase], bool] | None = None,
    return_to_builder_home: Callable[[], object],
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    result_timeout_seconds: float = RESULT_TIMEOUT_SECONDS,
    result_poll_interval_seconds: float = RESULT_POLL_INTERVAL_SECONDS,
) -> BuilderBaseAttackResult:
    """Run one attack and return to Builder Base home without replay."""

    def outcome(*, entered, verified=False, phase=None, stage, indeterminate=False, reason=""):
        return BuilderBaseAttackResult(
            battle_entered=entered,
            result_verified=verified,
            phase=phase,
            stage=stage,
            indeterminate=indeterminate,
            reason=reason,
        )

    try:
        entry = enter_battle()
    except Exception as exc:
        # The entry callback may fail after a tap reached the device. Without
        # a positive no-action result, a later visit must not replay it.
        return outcome(
            entered=False,
            stage="battle_entry",
            indeterminate=True,
            reason=f"Battle entry outcome is uncertain: {type(exc).__name__}: {exc}",
        )
    if getattr(entry, "battle_entered", False) is not True:
        uncertain = bool(
            getattr(entry, "attack_tapped", False)
            or getattr(entry, "find_now_tapped", False)
            or getattr(entry, "status", "") == "indeterminate"
        )
        return outcome(
            entered=False,
            stage="battle_entry",
            indeterminate=uncertain,
            reason=getattr(entry, "reason", "Battle entry was not verified."),
        )

    # Persist this checkpoint before any phase, deployment, or monitor work.
    progress_callback("battle_entered", battle_entered=True)

    try:
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Cancelled after verified battle entry.")

        phase_verification = verify_phase()
        phase_obj = getattr(phase_verification, "phase", None)
        phase = getattr(phase_obj, "name", "")
        if phase not in {"PHASE1", "PHASE2"}:
            return outcome(
                entered=True,
                stage="phase_verification",
                indeterminate=True,
                reason=getattr(
                    phase_verification, "reason", "Builder Base phase was not verified."
                ),
            )

        if phase == "PHASE1" and prepare_phase1 is not None:
            prepare_phase1()
            if cancel_check is not None and cancel_check():
                raise InterruptedError(
                    "Cancelled after Builder Base Phase 1 camera preparation."
                )

        deployment = deploy_troops(phase_verification)
        if getattr(deployment, "status", None) != "completed":
            return outcome(
                entered=True,
                stage="troop_deployment",
                indeterminate=True,
                reason=getattr(deployment, "reason", "Troop deployment did not complete."),
            )

        progress_callback(f"{phase.lower()}_troop_deployment_completed")

        result_verified = False
        if phase == "PHASE1":
            if wait_for_phase2 is None:
                return outcome(
                    entered=True,
                    phase=phase,
                    stage="phase2_verification",
                    indeterminate=True,
                    reason="Phase 1 completed without a Phase 2 verifier; attack is indeterminate.",
                )

            next_stage = wait_for_phase2()
            if not isinstance(next_stage, BuilderBaseNextStageResult):
                return outcome(
                    entered=True,
                    phase=phase,
                    stage="phase2_verification",
                    indeterminate=True,
                    reason="Next-stage verifier returned an invalid result.",
                )

            if next_stage.result_verified is True:
                result_verified = True
            else:
                phase2_verification = next_stage.phase_verification
                if (
                    not isinstance(phase2_verification, BuilderBasePhaseVerification)
                    or phase2_verification.phase != BuilderBasePhase.PHASE2
                    or phase2_verification.last_detected_phase != BuilderBasePhase.PHASE2
                    or phase2_verification.attempts < 2
                ):
                    return outcome(
                        entered=True,
                        phase=phase,
                        stage="phase2_verification",
                        indeterminate=True,
                        reason=(
                            next_stage.reason
                            or "Phase 2 was not positively verified; attack is indeterminate."
                        ),
                    )

                progress_callback("phase2_verified")
                if prepare_phase2 is not None:
                    progress_callback("phase2_camera_preparation")
                    prepare_phase2()
                    if cancel_check is not None and cancel_check():
                        raise InterruptedError(
                            "Cancelled after Builder Base Phase 2 camera preparation."
                        )
                phase2_deployment = deploy_troops(phase2_verification)
                if getattr(phase2_deployment, "status", None) != "completed":
                    return outcome(
                        entered=True,
                        phase="PHASE2",
                        stage="phase2_troop_deployment",
                        indeterminate=True,
                        reason=getattr(
                            phase2_deployment,
                            "reason",
                            "Phase 2 troop deployment did not complete.",
                        ),
                    )
                phase = "PHASE2"
                progress_callback("phase2_troop_deployment_completed")

        if not result_verified:
            verified, reason = wait_for_builder_base_result(
                capture_frame_fn=capture_frame_fn,
                detect_result=detect_result,
                speed_up_fn=speed_up_fn,
                cancel_check=cancel_check,
                sleep=sleep,
                timeout_seconds=result_timeout_seconds,
                poll_interval_seconds=result_poll_interval_seconds,
            )
            if not verified:
                return outcome(
                    entered=True,
                    phase=phase,
                    stage="result_monitor",
                    indeterminate=True,
                    reason=reason,
                )

        progress_callback("battle_result_verified")
        returned = return_to_builder_home()
        if getattr(returned, "completed", returned) is not True:
            return outcome(
                entered=True,
                stage="return_to_builder_home",
                indeterminate=True,
                reason=getattr(returned, "reason", "Builder Base home was not verified."),
            )

        return outcome(
            entered=True,
            verified=True,
            phase=phase,
            stage="builder_base_home_verified",
        )
    except Exception as exc:
        return outcome(
            entered=True,
            stage="attack_after_entry",
            indeterminate=True,
            reason=f"{type(exc).__name__}: {exc}",
        )
