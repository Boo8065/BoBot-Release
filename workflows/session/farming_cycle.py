from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

from core.runtime.lifecycle import DonationScreenRecoveryRequired, ScoutingLimitReached, ScreenRecoveryRequired, WorkflowCancelled

_PRE_ATTACK_RECOVERY = (ScoutingLimitReached, DonationScreenRecoveryRequired)

RESOURCE_NAMES = ("gold", "elixir", "dark_elixir")
VALID_COLLECTION_STATUSES = {"COMPLETED", "NO_TARGETS"}
HOME_VILLAGE_VERIFICATION = "HOME_VILLAGE_CANDIDATE"

BATCH_ATTACK_TARGET = 3

POST_BATTLE_REWARD_STATES = frozenset({
    "FIRST_CHEST",
    "SECOND_CHEST",
    "REWARD_SCREEN",
})


@dataclass(frozen=True)
class StorageCompletion:
    all_full: bool
    reliable: bool
    reason: str


@dataclass(frozen=True)
class FarmingCycleResult:
    completed: bool
    safety_stopped: bool
    stop_reason: str
    attacks_completed: int
    batches_completed: int
    batch_target: int
    storage_full: bool


def evaluate_storage_completion(player_hud) -> StorageCompletion:
    """Return full only when all bars are FULL; any reliable gap means continue."""

    if player_hud is None:
        return StorageCompletion(
            False, False, "Player HUD is unavailable."
        )

    resources = getattr(player_hud, "resources", None)
    if not isinstance(resources, dict):
        return StorageCompletion(
            False, False, "Player HUD resource readings are unavailable."
        )

    uncertain_reasons = []
    for resource_name in RESOURCE_NAMES:
        reading = resources.get(resource_name)
        if reading is None:
            uncertain_reasons.append(f"{resource_name} reading is missing")
            continue

        bar = getattr(reading, "bar", None)
        if bar is None:
            uncertain_reasons.append(f"{resource_name} bar reading is missing")
            continue

        status = getattr(bar, "status", None)
        ratio = getattr(bar, "fill_ratio", None)
        confidence = getattr(bar, "confidence", None)

        if status not in {"FULL", "NOT_FULL"}:
            uncertain_reasons.append(
                f"{resource_name} has an unknown or unreliable status ({status!r})"
            )
            continue

        if (
            not isinstance(ratio, (int, float))
            or isinstance(ratio, bool)
            or not math.isfinite(ratio)
            or not 0.0 <= ratio <= 1.0
        ):
            uncertain_reasons.append(f"{resource_name} has an invalid fill ratio")
            continue

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not math.isfinite(confidence)
            or confidence <= 0.0
        ):
            uncertain_reasons.append(f"{resource_name} has unreliable confidence")
            continue

        if status == "NOT_FULL":
            return StorageCompletion(
                False, True,
                f"{resource_name} is reliably NOT_FULL."
            )

    if uncertain_reasons:
        return StorageCompletion(
            False, False,
            "Could not verify every resource bar: " + "; ".join(uncertain_reasons) + ".",
        )
    return StorageCompletion(
        True, True, "Gold, Elixir, and Dark Elixir are all confirmed FULL."
    )


def _safe_stop(
    reason: str,
    attacks_completed: int,
    batches_completed: int,
    batch_target: int,
    *,
    logger,
) -> FarmingCycleResult:
    logger.error("[FARMING] SAFETY STOP: %s", reason)
    return FarmingCycleResult(
        completed=False,
        safety_stopped=True,
        stop_reason=reason,
        attacks_completed=attacks_completed,
        batches_completed=batches_completed,
        batch_target=batch_target,
        storage_full=False,
    )


def _validate_collection(resource_result) -> str | None:
    if resource_result is None:
        return "Resource workflow returned no result."

    status = getattr(resource_result, "collection_status", None)
    if status not in VALID_COLLECTION_STATUSES:
        return f"Resource collection was not safely completed (status={status!r})."

    return None


def _validate_star_bonus(star_bonus_result) -> str | None:
    """Require a completed Star Bonus phase and verified Home Village."""

    if star_bonus_result is None:
        return "Star Bonus workflow returned no result."

    if not getattr(star_bonus_result, "success", False):
        return "Star Bonus workflow did not complete successfully."

    if not getattr(star_bonus_result, "completed", False):
        return "Star Bonus phase is not confirmed complete."

    verification_state = getattr(
        star_bonus_result, "verification_state", None
    )

    if verification_state != HOME_VILLAGE_VERIFICATION:
        return (
            "Star Bonus phase did not verify Home Village "
            f"(state={verification_state!r})."
        )

    return None


def _validate_attack(attack_result) -> str | None:
    if not isinstance(attack_result, dict):
        return "Attack workflow returned an invalid result."

    scout_result = attack_result.get("scout_result")
    if scout_result is None:
        return "Attack workflow did not return a scouting result."

    if not getattr(scout_result, "success", False):
        return "Scouting did not complete successfully."

    if not getattr(scout_result, "target_found", False):
        return "No qualifying target was found."

    live_result = attack_result.get("live_result")
    if live_result is None:
        return "Live deployment did not run; no attack can be counted."

    if not getattr(live_result, "accepted", False):
        return "Live deployment was not accepted."

    if not getattr(live_result, "completed", False):
        return "Live deployment did not complete."

    if getattr(live_result, "stopped", True):
        return "Live deployment reported a stopped execution."

    if getattr(live_result, "indeterminate", True):
        return "Live deployment outcome is indeterminate."

    attack_started_at = getattr(live_result, "attack_started_at", None)
    if (
        not isinstance(attack_started_at, (int, float))
        or isinstance(attack_started_at, bool)
        or not math.isfinite(attack_started_at)
    ):
        return "Live deployment has no valid attack start timestamp."

    return None


def _validate_battle(battle_result) -> str | None:
    if battle_result is None:
        return "Battle workflow returned no monitor result."

    if not getattr(battle_result, "success", False):
        return "Battle monitoring did not complete successfully."

    verification_state = getattr(
        battle_result, "verification_state", None
    )
    if verification_state not in (
        {HOME_VILLAGE_VERIFICATION} | POST_BATTLE_REWARD_STATES
    ):
        return (
            "Post-battle screen was not positively identified "
            f"(state={verification_state!r})."
        )

    return None


def run_farming_cycle(
    *,
    resource_step: Callable[[], object],
    attack_step: Callable[[], object],
    battle_step: Callable[[object], object],
    sleep: Callable[[float], None],
    randint: Callable[[int, int], int],
    star_bonus_step: Callable[..., object] | None = None,
    post_battle_rewards_step: Callable[[object], object] | None = None,
    batch_restart_stop_step: Callable[[], object] | None = None,
    batch_restart_start_step: Callable[[], object] | None = None,
    screen_recovery_step: Callable[[ScreenRecoveryRequired], bool] | None = None,
    logger=None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str], object] | None = None,
    home_attack_target: int | None = None,
    initial_attacks_completed: int = 0,
    resume_incomplete: bool = False,
) -> FarmingCycleResult:
    """Run Star Bonus and normal farming, recovering in-place when required.

    ``home_attack_target`` optionally bounds this invocation to a number of
    successfully verified Home Base attacks, including Star Bonus attacks.
    When omitted, farming remains unlimited and the existing three-attack
    batch rest/restart behavior applies.

    A successful screen recovery preserves this invocation's attack and batch
    counters. Interrupted attacks are abandoned. Interrupted post-battle
    reward handlers are never replayed; recovery startup must establish a fresh
    Home Village state before resource collection resumes.
    """

    log = logger or logging.getLogger(__name__)

    def check_cancelled() -> None:
        if cancel_check is not None and cancel_check() is True:
            raise WorkflowCancelled(
                "Farming cycle cancelled at a safe workflow boundary."
            )

    def recover_screen(stage: str, exc: ScreenRecoveryRequired) -> bool:
        """Run the injected recovery workflow without masking user shutdown."""
        if screen_recovery_step is None:
            raise exc

        check_cancelled()
        log.warning("[RECOVERY] Restart requested during %s: %s", stage, exc)
        recovered = screen_recovery_step(exc)
        check_cancelled()

        if recovered is not True:
            log.error(
                "[RECOVERY] Recovery callback did not confirm success "
                "for stage %s.",
                stage,
            )
            return False

        log.info(
            "[RECOVERY] Screen recovery completed. Resuming farming "
            "at the safe boundary after %s.",
            stage,
        )
        return True

    def collect_resources(stage: str):
        """Retry after screen recovery; safely stop on ordinary failures."""
        while True:
            check_cancelled()
            try:
                return resource_step(), None
            except ScreenRecoveryRequired as exc:
                if not recover_screen(stage, exc):
                    return None, (
                        f"Screen recovery failed while {stage}."
                    )
            except WorkflowCancelled:
                raise
            except Exception as exc:
                return None, (
                    f"{stage.capitalize()} failed: "
                    f"{type(exc).__name__}: {exc}"
                )

    def interruptible_rest(duration: float) -> None:
        if cancel_check is None:
            sleep(duration)
            return

        remaining = float(duration)
        while remaining > 0:
            check_cancelled()
            interval = min(0.05, remaining)
            sleep(interval)
            remaining -= interval
            check_cancelled()

    if type(initial_attacks_completed) is not int or initial_attacks_completed < 0:
        return _safe_stop(
            "Initial completed-attack count must be a non-negative integer.",
            0,
            0,
            BATCH_ATTACK_TARGET,
            logger=log,
        )

    attacks_completed = initial_attacks_completed
    batch_target = BATCH_ATTACK_TARGET

    if (
        home_attack_target is not None
        and (
            not isinstance(home_attack_target, int)
            or isinstance(home_attack_target, bool)
            or home_attack_target <= 0
        )
    ):
        return _safe_stop(
            "Home Base attack target must be a positive integer or None.",
            attacks_completed,
            attacks_completed // BATCH_ATTACK_TARGET,
            batch_target,
            logger=log,
        )

    if home_attack_target is not None:
        batch_target = home_attack_target
    batches_completed, batch_attacks = divmod(attacks_completed, batch_target)

    if home_attack_target is not None and attacks_completed > home_attack_target:
        return _safe_stop(
            "Initial completed-attack count exceeds the Home Base target.",
            attacks_completed,
            0,
            batch_target,
            logger=log,
        )

    if (batch_restart_stop_step is None) != (
        batch_restart_start_step is None
    ):
        return _safe_stop(
            "Batch restart requires both shutdown and startup callbacks.",
            attacks_completed,
            batches_completed,
            batch_target,
            logger=log,
        )

    log.info(
        "[FARMING] Session started. First batch target: %d attacks.",
        batch_target,
    )

    # Star Bonus is reassessed from a fresh screen after any recovery.
    if star_bonus_step is not None:
        log.info(
            "[STAR BONUS] Starting priority phase before resource collection."
        )

        while True:
            try:
                if home_attack_target is None:
                    star_bonus_result = star_bonus_step()
                elif attacks_completed < home_attack_target:
                    star_bonus_result = star_bonus_step(
                        max_attacks=home_attack_target - attacks_completed
                    )
                else:
                    star_bonus_result = None
                break
            except ScreenRecoveryRequired as exc:
                if isinstance(exc, _PRE_ATTACK_RECOVERY):
                    attacks_completed += exc.completed_star_bonus_attacks
                    batch_attacks = attacks_completed % batch_target
                if not recover_screen("Star Bonus phase", exc):
                    return _safe_stop(
                        "Screen recovery failed during Star Bonus.",
                        attacks_completed,
                        batches_completed,
                        batch_target,
                        logger=log,
                    )
                # Re-enter the manager. It verifies Home Village and detects
                # the current Star Bonus state before issuing further actions.
                continue
            except WorkflowCancelled:
                raise
            except Exception as exc:
                return _safe_stop(
                    f"Star Bonus workflow failed: {type(exc).__name__}: {exc}",
                    attacks_completed,
                    batches_completed,
                    batch_target,
                    logger=log,
                )

        star_bonus_attacks = getattr(
            star_bonus_result, "attacks_completed", 0
        ) if star_bonus_result is not None else 0
        if (
            not isinstance(star_bonus_attacks, int)
            or isinstance(star_bonus_attacks, bool)
            or star_bonus_attacks < 0
        ):
            return _safe_stop(
                "Star Bonus returned an invalid completed-attack count.",
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        attacks_completed += star_bonus_attacks
        batch_attacks = attacks_completed % batch_target

        star_bonus_error = (
            _validate_star_bonus(star_bonus_result)
            if star_bonus_result is not None else None
        )
        if star_bonus_error:
            return _safe_stop(
                star_bonus_error,
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        if (
            home_attack_target is not None
            and star_bonus_attacks > home_attack_target
        ):
            return _safe_stop(
                "Star Bonus exceeded the Home Base attack target.",
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        if star_bonus_result is None:
            log.info(
                "[STAR BONUS] Home attack target already reached (%d/%d); "
                "checking resources without starting another bonus attack.",
                attacks_completed,
                home_attack_target,
            )
        else:
            log.info(
                "[STAR BONUS] Phase completed successfully; "
                "Home Village verified. Attacks counted=%d/%s. "
                "Proceeding to resource collection.",
                attacks_completed,
                home_attack_target if home_attack_target is not None else "unbounded",
            )
    else:
        log.info(
            "[STAR BONUS] No Star Bonus callback configured; "
            "continuing with the existing farming sequence."
        )

    # Initial collection is retried only after a successful recovery.
    resource_result, recovery_error = collect_resources(
        "initial resource collection"
    )
    if recovery_error:
        return _safe_stop(
            recovery_error,
            attacks_completed,
            batches_completed,
            batch_target,
            logger=log,
        )

    collection_error = _validate_collection(resource_result)
    if collection_error:
        return _safe_stop(
            collection_error,
            attacks_completed,
            batches_completed,
            batch_target,
            logger=log,
        )

    storage = evaluate_storage_completion(
        getattr(resource_result, "player_hud", None)
        if getattr(resource_result, "hud_read_success", False)
        else None
    )

    if storage.all_full and not (
        resume_incomplete
        and home_attack_target is not None
        and attacks_completed < home_attack_target
    ):
        log.info("[FARMING] %s", storage.reason)
        return FarmingCycleResult(
            True, False, "All three storages are full.",
            attacks_completed, batches_completed, batch_target, True,
        )

    if not storage.reliable:
        log.warning(
            "[FARMING] Initial storage reading unavailable or unreliable: %s "
            "Farming will continue; storage completion cannot be declared.",
            storage.reason,
        )

    if (
        home_attack_target is not None
        and attacks_completed >= home_attack_target
    ):
        reason = (
            f"Home Base attack target reached "
            f"({attacks_completed}/{home_attack_target}) by Star Bonus attacks."
        )
        log.info("[FARMING] %s", reason)
        return FarmingCycleResult(
            True,
            False,
            reason,
            attacks_completed,
            batches_completed,
            batch_target,
            False,
        )

    while True:
        check_cancelled()
        log.info(
            "[FARMING] Starting attack %d. Batch progress: %d/%d.",
            attacks_completed + 1,
            batch_attacks,
            batch_target,
        )

        try:
            attack_result = attack_step()
        except ScreenRecoveryRequired as exc:
            if recover_screen("attack workflow", exc):
                # The interrupted attack is abandoned, never replayed.
                # Start a new attack from the verified Home Village.
                if progress_callback is not None and not isinstance(exc, _PRE_ATTACK_RECOVERY):
                    progress_callback("cycle_attack_abandoned")
                continue
            return _safe_stop(
                "Screen recovery failed during attack workflow.",
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )
        except WorkflowCancelled:
            raise
        except Exception as exc:
            return _safe_stop(
                f"Attack workflow failed: {type(exc).__name__}: {exc}",
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        attack_error = _validate_attack(attack_result)
        if attack_error:
            return _safe_stop(
                attack_error,
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        try:
            battle_result = battle_step(attack_result)
        except ScreenRecoveryRequired as exc:
            if recover_screen("battle monitoring", exc):
                # The battle outcome is uncertain. Abandon this attack and
                # begin a fresh attack after recovery; do not count it.
                if progress_callback is not None:
                    progress_callback("cycle_attack_abandoned")
                continue
            return _safe_stop(
                "Screen recovery failed during battle monitoring.",
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )
        except WorkflowCancelled:
            raise
        except Exception as exc:
            return _safe_stop(
                f"Battle workflow failed: {type(exc).__name__}: {exc}",
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        battle_error = _validate_battle(battle_result)
        if battle_error:
            return _safe_stop(
                battle_error,
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        # Resolve positively identified post-battle rewards before counting
        # the attack. If interrupted, never invoke the reward handler again.
        battle_state = getattr(
            battle_result, "verification_state", None
        )
        rewards_interrupted = False

        if battle_state in POST_BATTLE_REWARD_STATES:
            if post_battle_rewards_step is None:
                return _safe_stop(
                    "A post-battle reward screen was detected, but no "
                    "post-battle rewards handler is configured.",
                    attacks_completed,
                    batches_completed,
                    batch_target,
                    logger=log,
                )

            try:
                rewards_result = post_battle_rewards_step(battle_result)
            except ScreenRecoveryRequired as exc:
                if not recover_screen("post-battle reward handling", exc):
                    return _safe_stop(
                        "Screen recovery failed during post-battle rewards.",
                        attacks_completed,
                        batches_completed,
                        batch_target,
                        logger=log,
                    )
                rewards_interrupted = True
                log.warning(
                    "[POST-BATTLE REWARDS] Handler was interrupted. "
                    "It will not be replayed; the attack will remain "
                    "uncounted and farming will resume at resource collection."
                )
            except WorkflowCancelled:
                raise
            except Exception as exc:
                return _safe_stop(
                    f"Post-battle rewards workflow failed: "
                    f"{type(exc).__name__}: {exc}",
                    attacks_completed,
                    batches_completed,
                    batch_target,
                    logger=log,
                )

            if not rewards_interrupted:
                if rewards_result is None or not getattr(
                    rewards_result, "success", False
                ):
                    return _safe_stop(
                        "Post-battle rewards workflow did not complete successfully.",
                        attacks_completed,
                        batches_completed,
                        batch_target,
                        logger=log,
                    )

                resulting_state = getattr(
                    rewards_result, "resulting_state", None
                )
                if resulting_state != HOME_VILLAGE_VERIFICATION:
                    return _safe_stop(
                        "Post-battle rewards did not finish at verified "
                        f"Home Village (state={resulting_state!r}).",
                        attacks_completed,
                        batches_completed,
                        batch_target,
                        logger=log,
                    )

                log.info(
                    "[POST-BATTLE REWARDS] Completed; Home Village verified."
                )

        check_cancelled()

        # Count only if deployment, battle, and required rewards all reached
        # their verified boundary. An interrupted reward remains uncounted.
        if not rewards_interrupted:
            attacks_completed += 1
            batch_attacks += 1

        # After interrupted reward handling, recovery startup has already
        # re-established Home Village. Do not replay the reward handler.
        resource_result, recovery_error = collect_resources(
            "post-battle resource collection"
        )
        if recovery_error:
            return _safe_stop(
                recovery_error,
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        collection_error = _validate_collection(resource_result)
        if collection_error:
            return _safe_stop(
                collection_error,
                attacks_completed,
                batches_completed,
                batch_target,
                logger=log,
            )

        storage = evaluate_storage_completion(
            getattr(resource_result, "player_hud", None)
            if getattr(resource_result, "hud_read_success", False)
            else None
        )

        if storage.all_full and not (
            resume_incomplete
            and home_attack_target is not None
            and attacks_completed < home_attack_target
        ):
            log.info("[FARMING] %s", storage.reason)
            return FarmingCycleResult(
                True, False, "All three storages are full.",
                attacks_completed, batches_completed, batch_target, True,
            )

        if not storage.reliable:
            log.warning(
                "[FARMING] Storage reading unavailable or unreliable: %s "
                "Continuing without declaring completion.",
                storage.reason,
            )

        # A bounded account cycle ends at its verified attack target before
        # the generic three-attack batch rest/restart can run. The unlimited
        # default below retains the original batch behavior unchanged.
        if (
            home_attack_target is not None
            and attacks_completed >= home_attack_target
        ):
            reason = (
                f"Home Base attack target reached "
                f"({attacks_completed}/{home_attack_target})."
            )
            log.info("[FARMING] %s", reason)
            return FarmingCycleResult(
                True,
                False,
                reason,
                attacks_completed,
                batches_completed,
                batch_target,
                False,
            )

        log.info(
            "[FARMING] Completed attacks: %d. Batch progress: %d/%d.",
            attacks_completed, batch_attacks, batch_target,
        )

        if batch_attacks >= batch_target:
            batches_completed += 1
            rest_minutes = randint(1, 2)

            if not 1 <= rest_minutes <= 2:
                return _safe_stop(
                    "Random rest duration was outside the allowed 1-2 minutes.",
                    attacks_completed, batches_completed, batch_target,
                    logger=log,
                )

            # Existing scheduled batch restart behavior remains unchanged.
            if batch_restart_stop_step is not None:
                log.info(
                    "[BATCH RESTART] Closing Clash of Clans "
                    "before the scheduled rest."
                )

                try:
                    check_cancelled()
                    batch_restart_stop_step()
                    check_cancelled()
                except WorkflowCancelled:
                    raise
                except Exception as exc:
                    return _safe_stop(
                        "Batch restart could not verify game shutdown: "
                        f"{type(exc).__name__}: {exc}",
                        attacks_completed, batches_completed, batch_target,
                        logger=log,
                    )

                log.info(
                    "[BATCH RESTART] Clash of Clans process exit verified."
                )

            log.info(
                "[FARMING] Batch %d completed. Resting for %d minutes.",
                batches_completed, rest_minutes,
            )

            try:
                interruptible_rest(rest_minutes * 60)
            except WorkflowCancelled:
                raise
            except Exception as exc:
                return _safe_stop(
                    f"Batch rest failed: {type(exc).__name__}: {exc}",
                    attacks_completed, batches_completed, batch_target,
                    logger=log,
                )

            if batch_restart_start_step is not None:
                log.info(
                    "[BATCH RESTART] Relaunching Clash of Clans "
                    "and verifying Home Village."
                )

                try:
                    check_cancelled()
                    startup_result = batch_restart_start_step()
                    check_cancelled()
                except WorkflowCancelled:
                    raise
                except Exception as exc:
                    return _safe_stop(
                        "Batch restart startup failed: "
                        f"{type(exc).__name__}: {exc}",
                        attacks_completed, batches_completed, batch_target,
                        logger=log,
                    )

                if (
                    getattr(startup_result, "state", None)
                    != HOME_VILLAGE_VERIFICATION
                ):
                    return _safe_stop(
                        "Batch restart stopped because Home Village "
                        "verification did not pass.",
                        attacks_completed, batches_completed, batch_target,
                        logger=log,
                    )

                log.info(
                    "[BATCH RESTART] Home Village independently verified."
                )

            batch_attacks = 0
            batch_target = BATCH_ATTACK_TARGET

            log.info(
                "[FARMING] Restart and rest complete. "
                "Next batch target: %d attacks.",
                batch_target,
            )
