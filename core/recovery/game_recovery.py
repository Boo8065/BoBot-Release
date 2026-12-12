import logging
import math
import random
import time
from dataclasses import dataclass
from typing import Callable

from core.runtime.lifecycle import ScreenRecoveryRequired, WorkflowCancelled
from core.runtime.timing import WaitPolicy, wait_until


RECOVERY_DELAY_MIN_SECONDS = 60
RECOVERY_DELAY_MAX_SECONDS = RECOVERY_DELAY_MIN_SECONDS
MAX_RECOVERY_ATTEMPTS = 2
RECOVERY_POLL_INTERVAL_SECONDS = 0.05


@dataclass(frozen=True)
class RecoveryResult:
    success: bool
    attempts: int
    cancelled: bool = False
    startup_result: object = None
    reason: str = ""


def run_game_recovery(
    startup: Callable[[], object],
    *,
    prepare: Callable[[], object] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    max_attempts: int = MAX_RECOVERY_ATTEMPTS,
    delay_min_seconds: float = RECOVERY_DELAY_MIN_SECONDS,
    delay_max_seconds: float = RECOVERY_DELAY_MAX_SECONDS,
    uniform: Callable[[float, float], float] = random.uniform,
    wait_until_fn: Callable = wait_until,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    logger=logging,
) -> RecoveryResult:
    """Perform bounded, cancellation-aware startup recovery attempts."""

    if not callable(startup):
        raise TypeError("startup must be callable")
    if prepare is not None and not callable(prepare):
        raise TypeError("prepare must be callable")

    if (
        not isinstance(max_attempts, int)
        or isinstance(max_attempts, bool)
        or not 1 <= max_attempts <= MAX_RECOVERY_ATTEMPTS
    ):
        raise ValueError(
            f"max_attempts must be between 1 and {MAX_RECOVERY_ATTEMPTS}"
        )

    if (
        isinstance(delay_min_seconds, bool)
        or not isinstance(delay_min_seconds, (int, float))
        or isinstance(delay_max_seconds, bool)
        or not isinstance(delay_max_seconds, (int, float))
        or not math.isfinite(delay_min_seconds)
        or not math.isfinite(delay_max_seconds)
        or delay_min_seconds < 0
        or delay_max_seconds < delay_min_seconds
    ):
        raise ValueError("Invalid recovery delay range")

    if cancel_check is not None and cancel_check():
        return RecoveryResult(
            success=False,
            attempts=0,
            cancelled=True,
            reason="Recovery cancelled before starting",
        )

    for attempt in range(1, max_attempts + 1):
        if prepare is not None:
            if cancel_check is not None and cancel_check():
                return RecoveryResult(
                    success=False,
                    attempts=attempt - 1,
                    cancelled=True,
                    reason="Recovery cancelled before preparation",
                )

            logger.warning(
                "[RECOVERY] Preparing recovery attempt %d/%d",
                attempt,
                max_attempts,
            )

            try:
                prepare()
            except WorkflowCancelled:
                logger.warning("[RECOVERY] Preparation cancelled")
                return RecoveryResult(
                    success=False,
                    attempts=attempt,
                    cancelled=True,
                    reason="Recovery preparation cancelled",
                )
            except Exception as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
                logger.exception(
                    "[RECOVERY] Preparation attempt %d/%d failed",
                    attempt,
                    max_attempts,
                )
                if attempt == max_attempts:
                    return RecoveryResult(
                        success=False,
                        attempts=attempt,
                        reason=f"Recovery attempts exhausted: {last_reason}",
                    )
                continue

            if cancel_check is not None and cancel_check():
                return RecoveryResult(
                    success=False,
                    attempts=attempt,
                    cancelled=True,
                    reason="Recovery cancelled after preparation",
                )

        delay = uniform(delay_min_seconds, delay_max_seconds)

        if (
            isinstance(delay, bool)
            or not isinstance(delay, (int, float))
            or not math.isfinite(delay)
            or not delay_min_seconds <= delay <= delay_max_seconds
        ):
            raise ValueError("Recovery delay generator returned an invalid value")

        logger.warning(
            "[RECOVERY] Attempt %d/%d | waiting %.1f seconds before startup",
            attempt,
            max_attempts,
            delay,
        )

        delay_started = monotonic()

        def delay_completed():
            return monotonic() - delay_started >= delay

        delay_result = wait_until_fn(
            WaitPolicy(
                name=f"Recovery delay {attempt}/{max_attempts}",
                timeout_seconds=delay + 1.0,
                poll_interval_seconds=RECOVERY_POLL_INTERVAL_SECONDS,
                settle_seconds=0,
            ),
            delay_completed,
            cancel_check=cancel_check,
            monotonic=monotonic,
            sleep=sleep,
        )

        if delay_result.cancelled:
            logger.warning("[RECOVERY] Cancelled during recovery delay")
            return RecoveryResult(
                success=False,
                attempts=attempt - 1,
                cancelled=True,
                reason="Recovery cancelled during delay",
            )

        if not delay_result.success:
            logger.error(
                "[RECOVERY] Recovery delay failed: %s",
                delay_result.reason,
            )
            return RecoveryResult(
                success=False,
                attempts=attempt - 1,
                reason=f"Recovery delay failed: {delay_result.reason}",
            )

        if cancel_check is not None and cancel_check():
            return RecoveryResult(
                success=False,
                attempts=attempt - 1,
                cancelled=True,
                reason="Recovery cancelled before startup",
            )

        logger.warning(
            "[RECOVERY] Starting recovery attempt %d/%d",
            attempt,
            max_attempts,
        )

        try:
            startup_result = startup()
        except Exception as exc:
            # A lost screen is also a WorkflowCancelled, but it only fails this
            # attempt unless a stop was requested.
            if isinstance(exc, WorkflowCancelled) and (
                not isinstance(exc, ScreenRecoveryRequired)
                or (cancel_check is not None and cancel_check())
            ):
                logger.warning("[RECOVERY] Startup cancelled")
                return RecoveryResult(
                    success=False,
                    attempts=attempt,
                    cancelled=True,
                    reason="Startup cancelled",
                )
            logger.exception(
                "[RECOVERY] Startup attempt %d/%d failed",
                attempt,
                max_attempts,
            )
            last_reason = f"{type(exc).__name__}: {exc}"
        else:
            logger.info(
                "[RECOVERY] Startup attempt %d/%d completed successfully",
                attempt,
                max_attempts,
            )
            return RecoveryResult(
                success=True,
                attempts=attempt,
                startup_result=startup_result,
                reason="Startup recovery completed",
            )

        if attempt == max_attempts:
            return RecoveryResult(
                success=False,
                attempts=attempt,
                reason=f"Recovery attempts exhausted: {last_reason}",
            )

    return RecoveryResult(
        success=False,
        attempts=max_attempts,
        reason="Recovery attempts exhausted",
    )
