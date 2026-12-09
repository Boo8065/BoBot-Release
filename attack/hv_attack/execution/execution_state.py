"""Offline execution lifecycle state management.

This module tracks simulation lifecycle transitions only.
It performs no device I/O, emulator interaction, or deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class ExecutionPhase(StrEnum):
    """Supported execution lifecycle phases."""

    IDLE = "idle"
    VALIDATING = "validating"
    READY = "ready"
    RUNNING_SIMULATION = "running_simulation"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    ABORTED = "aborted"


@dataclass(frozen=True)
class StateTransition:
    """Immutable record of one accepted state transition."""

    sequence: int
    from_phase: ExecutionPhase
    to_phase: ExecutionPhase
    reason: str


class ExecutionState:
    """Controls and records valid offline execution lifecycle transitions."""

    _ALLOWED_TRANSITIONS = MappingProxyType({
        ExecutionPhase.IDLE: frozenset({
            ExecutionPhase.VALIDATING,
        }),
        ExecutionPhase.VALIDATING: frozenset({
            ExecutionPhase.READY,
        }),
        ExecutionPhase.READY: frozenset({
            ExecutionPhase.RUNNING_SIMULATION,
        }),
        ExecutionPhase.RUNNING_SIMULATION: frozenset({
            ExecutionPhase.VERIFYING,
        }),
        ExecutionPhase.VERIFYING: frozenset({
            ExecutionPhase.COMPLETED,
        }),
        ExecutionPhase.COMPLETED: frozenset(),
        ExecutionPhase.ABORTED: frozenset(),
    })

    def __init__(self) -> None:
        self._phase = ExecutionPhase.IDLE
        self._history: list[StateTransition] = []

    @property
    def phase(self) -> ExecutionPhase:
        """Return the current lifecycle phase."""
        return self._phase

    @property
    def history(self) -> tuple[StateTransition, ...]:
        """Return an immutable snapshot of transition history."""
        return tuple(self._history)

    @property
    def is_terminal(self) -> bool:
        """Whether execution has reached a terminal phase."""
        return self._phase in {
            ExecutionPhase.COMPLETED,
            ExecutionPhase.ABORTED,
        }

    @property
    def is_active(self) -> bool:
        """Whether execution has started but is not terminal."""
        return self._phase not in {
            ExecutionPhase.IDLE,
            ExecutionPhase.COMPLETED,
            ExecutionPhase.ABORTED,
        }

    def can_transition(self, target: ExecutionPhase) -> bool:
        """Check whether a transition is allowed without changing state."""
        if not isinstance(target, ExecutionPhase):
            return False

        if target == ExecutionPhase.ABORTED:
            return not self.is_terminal

        return target in self._ALLOWED_TRANSITIONS[self._phase]

    def transition(
        self,
        target: ExecutionPhase,
        *,
        reason: str,
    ) -> StateTransition:
        """Apply one valid transition and append its audit record.

        Invalid transitions raise ValueError and leave state/history unchanged.
        Every accepted transition requires a non-empty reason.
        """

        if not isinstance(target, ExecutionPhase):
            raise ValueError("target must be an ExecutionPhase")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("transition reason must be a non-empty string")

        if not self.can_transition(target):
            raise ValueError(
                f"invalid execution transition: "
                f"{self._phase.value} -> {target.value}"
            )

        record = StateTransition(
            sequence=len(self._history) + 1,
            from_phase=self._phase,
            to_phase=target,
            reason=reason.strip(),
        )

        self._phase = target
        self._history.append(record)

        return record

    def abort(self, *, reason: str) -> StateTransition:
        """Move any nonterminal execution phase to ABORTED."""
        return self.transition(
            ExecutionPhase.ABORTED,
            reason=reason,
        )
