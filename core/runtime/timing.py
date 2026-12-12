import inspect
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from core.runtime.lifecycle import WorkflowCancelled


@dataclass(frozen=True)
class WaitPolicy:
    name: str
    timeout_seconds: float = 10.0
    poll_interval_seconds: float = 1.0
    settle_seconds: float = 0.5


@dataclass
class WaitResult:
    name: str
    success: bool
    elapsed_seconds: float
    value: object = None
    reason: str = ""
    cancelled: bool = False


def _sleep_with_cancellation(
    duration: float,
    cancel_check: Callable[[], bool] | None,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Sleep for a duration; return True if cancellation was requested."""
    if duration <= 0:
        return bool(cancel_check and cancel_check())

    if cancel_check is None:
        sleep(duration)
        return False

    remaining = duration
    interval = 0.05

    while remaining > 0:
        if cancel_check():
            return True

        step = min(interval, remaining)
        started = monotonic()
        sleep(step)
        elapsed = monotonic() - started
        remaining -= max(elapsed, step)

    return bool(cancel_check())


def wait_until[T](
    policy: WaitPolicy,
    check: Callable[..., T],
    *,
    cancel_check: Callable[[], bool] | None = None,
    monotonic: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    propagate_check_exceptions: bool = False,
) -> WaitResult:
    """Poll within a deadline, with optional cooperative cancellation."""
    clock = monotonic or time.monotonic
    sleep_fn = sleep or time.sleep

    timing_values = (
        (policy.timeout_seconds, "timeout_seconds"),
        (policy.poll_interval_seconds, "poll_interval_seconds"),
        (policy.settle_seconds, "settle_seconds"),
    )

    for value, name in timing_values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")

    if policy.timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if policy.poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be positive")
    if policy.settle_seconds < 0:
        raise ValueError("settle_seconds must be non-negative")

    started = clock()
    deadline = started + policy.timeout_seconds
    last_error = ""

    logging.info(
        "[TIMING] %s started | timeout=%.1fs | poll=%.1fs",
        policy.name, policy.timeout_seconds, policy.poll_interval_seconds,
    )

    try:
        accepts_budget = len(inspect.signature(check).parameters) > 0
    except (TypeError, ValueError):
        accepts_budget = False

    def cancelled_result() -> WaitResult:
        elapsed = clock() - started
        logging.info(
            "[TIMING] %s cancelled | elapsed=%.2fs",
            policy.name, elapsed,
        )
        return WaitResult(
            policy.name,
            False,
            elapsed,
            reason="Cancelled",
            cancelled=True,
        )

    def run_check(remaining: float):
        nonlocal last_error
        try:
            return check(remaining) if accepts_budget else check()
        except WorkflowCancelled:
            raise
        except Exception as exc:
            if propagate_check_exceptions:
                raise

            last_error = f"{type(exc).__name__}: {exc}"
            logging.warning(
                "[TIMING] %s check failed: %s", policy.name, last_error,
            )
            return None

    while True:
        if cancel_check is not None and cancel_check():
            return cancelled_result()

        remaining = deadline - clock()
        if remaining <= 0:
            break

        value = run_check(remaining)

        remaining = deadline - clock()
        if remaining <= 0:
            break

        if value:
            if policy.settle_seconds > 0:
                if remaining < policy.settle_seconds:
                    return WaitResult(
                        policy.name,
                        False,
                        clock() - started,
                        reason="Not enough time remaining to settle",
                    )

                if _sleep_with_cancellation(
                    policy.settle_seconds,
                    cancel_check,
                    monotonic=clock,
                    sleep=sleep_fn,
                ):
                    return cancelled_result()

            if cancel_check is not None and cancel_check():
                return cancelled_result()

            remaining = deadline - clock()
            if remaining <= 0:
                break

            value = run_check(remaining)
            elapsed = clock() - started

            if elapsed <= policy.timeout_seconds and value:
                logging.info(
                    "[TIMING] %s succeeded | elapsed=%.2fs",
                    policy.name, elapsed,
                )
                return WaitResult(
                    policy.name, True, elapsed, value=value,
                )

        remaining = deadline - clock()
        if remaining <= 0:
            break

        if _sleep_with_cancellation(
            min(policy.poll_interval_seconds, remaining),
            cancel_check,
            monotonic=clock,
            sleep=sleep_fn,
        ):
            return cancelled_result()

    elapsed = clock() - started
    reason = "Timed out"
    if last_error:
        reason += f"; last check error: {last_error}"

    logging.error(
        "[TIMING] %s failed | elapsed=%.2fs | %s",
        policy.name, elapsed, reason,
    )
    return WaitResult(policy.name, False, elapsed, reason=reason)
