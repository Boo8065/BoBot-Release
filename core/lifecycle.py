"""Application lifecycle and controlled shutdown coordination."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from threading import RLock
from types import MappingProxyType


class WorkflowCancelled(RuntimeError):
    """Controlled workflow cancellation with optional deployment metadata."""

    def __init__(
        self,
        message,
        *,
        executed_taps=None,
        indeterminate=None,
        attack_started_at=None,
    ):
        super().__init__(message)

        if executed_taps is not None and (
            type(executed_taps) is not int or executed_taps < 0
        ):
            raise ValueError("executed_taps must be a non-negative integer")

        if indeterminate is not None and type(indeterminate) is not bool:
            raise ValueError("indeterminate must be a boolean or None")

        if executed_taps is not None and indeterminate is None:
            raise ValueError(
                "deployment metadata requires an indeterminate flag"
            )

        if attack_started_at is not None and (
            isinstance(attack_started_at, bool)
            or not isinstance(attack_started_at, (int, float))
            or not math.isfinite(attack_started_at)
        ):
            raise ValueError("attack_started_at must be a finite number or None")

        self.executed_taps = executed_taps
        self.indeterminate = indeterminate
        self.attack_started_at = attack_started_at


class ScreenRecoveryRequired(WorkflowCancelled):
    """Signal that runtime screen recovery is required at a safe boundary."""


class DonationScreenRecoveryRequired(ScreenRecoveryRequired):
    """The donation screen stayed open before matchmaking started."""

    completed_star_bonus_attacks = 0


class ScoutingLimitReached(ScreenRecoveryRequired):
    """Restart matchmaking after exhausting scouting before deployment."""

    def __init__(self, villages_checked: int):
        super().__init__(
            f"No qualifying village found after scouting {villages_checked} villages."
        )
        self.completed_star_bonus_attacks = 0


class LifecycleState(StrEnum):
    """Supported application lifecycle states."""

    STARTING = "starting"
    READY = "ready"
    RUNNING = "running"
    STOP_REQUESTED = "stop_requested"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True)
class LifecycleTransition:
    """Immutable record of an accepted lifecycle transition."""

    sequence: int
    from_state: LifecycleState
    to_state: LifecycleState
    reason: str


class LifecycleManager:
    """Thread-safe application lifecycle and shutdown coordinator."""

    _ALLOWED_TRANSITIONS = MappingProxyType({
        LifecycleState.STARTING: frozenset({
            LifecycleState.READY,
            LifecycleState.STOP_REQUESTED,
            LifecycleState.FAILED,
        }),
        LifecycleState.READY: frozenset({
            LifecycleState.RUNNING,
            LifecycleState.STOP_REQUESTED,
            LifecycleState.FAILED,
        }),
        LifecycleState.RUNNING: frozenset({
            LifecycleState.STOP_REQUESTED,
            LifecycleState.FAILED,
        }),
        LifecycleState.STOP_REQUESTED: frozenset({
            LifecycleState.STOPPING,
            LifecycleState.FAILED,
        }),
        LifecycleState.STOPPING: frozenset({
            LifecycleState.STOPPED,
            LifecycleState.FAILED,
        }),
        LifecycleState.STOPPED: frozenset(),
        LifecycleState.FAILED: frozenset(),
    })

    def __init__(self) -> None:
        self._state = LifecycleState.STARTING
        self._history: list[LifecycleTransition] = []
        self._shutdown_requested = False
        self._shutdown_reason: str | None = None
        self._lock = RLock()

    @staticmethod
    def _validate_reason(reason: str) -> str:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("transition reason must be a non-empty string")
        return reason.strip()

    @property
    def state(self) -> LifecycleState:
        """Return the current application lifecycle state."""
        with self._lock:
            return self._state

    @property
    def history(self) -> tuple[LifecycleTransition, ...]:
        """Return an immutable snapshot of lifecycle history."""
        with self._lock:
            return tuple(self._history)

    @property
    def shutdown_requested(self) -> bool:
        """Whether a user or operator shutdown request was accepted."""
        with self._lock:
            return self._shutdown_requested

    @property
    def shutdown_reason(self) -> str | None:
        """Return the original accepted shutdown reason."""
        with self._lock:
            return self._shutdown_reason

    @property
    def accepts_new_work(self) -> bool:
        """Whether the application may begin another unit of work."""
        with self._lock:
            return self._state in {
                LifecycleState.READY,
                LifecycleState.RUNNING,
            } and not self._shutdown_requested

    @property
    def is_terminal(self) -> bool:
        """Whether the application has reached a terminal state."""
        with self._lock:
            return self._state in {
                LifecycleState.STOPPED,
                LifecycleState.FAILED,
            }

    def can_transition(self, target: LifecycleState) -> bool:
        """Check whether a transition is allowed without changing state."""
        with self._lock:
            if not isinstance(target, LifecycleState):
                return False
            return target in self._ALLOWED_TRANSITIONS[self._state]

    def transition(
        self,
        target: LifecycleState,
        *,
        reason: str,
    ) -> LifecycleTransition:
        """Apply a valid transition and record its reason."""
        if not isinstance(target, LifecycleState):
            raise ValueError("target must be a LifecycleState")

        clean_reason = self._validate_reason(reason)

        with self._lock:
            if target not in self._ALLOWED_TRANSITIONS[self._state]:
                raise ValueError(
                    f"invalid lifecycle transition: "
                    f"{self._state.value} -> {target.value}"
                )

            record = LifecycleTransition(
                sequence=len(self._history) + 1,
                from_state=self._state,
                to_state=target,
                reason=clean_reason,
            )

            self._state = target
            self._history.append(record)
            return record

    def request_shutdown(self, *, reason: str) -> bool:
        """Accept one shutdown request while the application is active.

        The first accepted reason is preserved. Duplicate or late requests
        return False without modifying lifecycle history.
        """
        clean_reason = self._validate_reason(reason)

        with self._lock:
            if self._shutdown_requested:
                return False

            if self._state not in {
                LifecycleState.STARTING,
                LifecycleState.READY,
                LifecycleState.RUNNING,
            }:
                return False

            self._shutdown_requested = True
            self._shutdown_reason = clean_reason

            self.transition(
                LifecycleState.STOP_REQUESTED,
                reason=clean_reason,
            )
            return True
