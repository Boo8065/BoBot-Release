"""Offline-only deployment simulation. Never connects to a device or executes taps."""

from collections.abc import Callable
from dataclasses import dataclass

from attack.hv_attack.deployment_plan import DeploymentPlan, PlannedAction
from attack.hv_attack.runtime_guards import action_succeeded


@dataclass(frozen=True)
class SimulationResult:
    accepted: bool
    completed_steps: tuple[str, ...]
    error: str | None


def simulate_deployment(
    plan: DeploymentPlan,
    *,
    battlefield_verified: bool,
    screenshot_fresh: bool,
    dispatch_simulated: Callable[[PlannedAction], bool],
    verify_postcondition: Callable[[PlannedAction], bool],
) -> SimulationResult:
    """Simulate a plan with explicit approvals and fail-closed outcomes.

    Callbacks must be test-only. This module deliberately has no device,
    screenshot, coordinate, or input integration.
    """
    if not isinstance(plan, DeploymentPlan) or not plan.accepted:
        return SimulationResult(False, (), "deployment plan is not accepted")

    if not screenshot_fresh:
        return SimulationResult(False, (), "screenshot is not fresh")

    if not battlefield_verified:
        return SimulationResult(False, (), "battlefield is not verified")

    if not callable(dispatch_simulated):
        return SimulationResult(False, (), "simulation dispatcher is missing")

    if not callable(verify_postcondition):
        return SimulationResult(False, (), "postcondition verifier is missing")

    completed: list[str] = []

    for action in plan.actions:
        if not isinstance(action, PlannedAction):
            return SimulationResult(
                False, tuple(completed), "plan contains an invalid action"
            )

        # Monitoring is a non-dispatch planning marker, not a troop action.
        if action.step == "battle_monitor":
            continue

        # Speed-up is deliberately unsupported by this simulator.
        if action.step == "speed_up":
            return SimulationResult(
                False, tuple(completed), "speed-up is not supported"
            )

        try:
            command_ok = dispatch_simulated(action)
        except Exception:
            return SimulationResult(
                False, tuple(completed), "simulated dispatch raised an error"
            )

        if command_ok is not True:
            return SimulationResult(
                False, tuple(completed), "simulated command failed"
            )

        try:
            postcondition_ok = verify_postcondition(action)
        except Exception:
            return SimulationResult(
                False, tuple(completed), "postcondition verification raised an error"
            )

        guard = action_succeeded(
            command_succeeded=command_ok is True,
            postcondition_verified=postcondition_ok is True,
        )
        if not guard.allowed:
            return SimulationResult(False, tuple(completed), guard.reason)

        completed.append(action.step)

    return SimulationResult(True, tuple(completed), None)
