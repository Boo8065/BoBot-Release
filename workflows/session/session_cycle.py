"""The repeating farming cycle for one loaded account.

Each cycle runs Home Village, the optional Builder Base visit, the closing
resource check, and Clan Capital, then switches account or rests. Progress is
saved at every stage boundary so a relaunch never replays a used attack slot.

``main.py`` supplies the workflow calls and turns a ``CycleOutcome`` into the
application result.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from core.runtime.lifecycle import ScreenRecoveryRequired, WorkflowCancelled
from core.state.state_models import (
    DEFAULT_ATTACK_RANGES,
    DEFAULT_CYCLE_ATTACKS,
    MAX_CYCLE_ATTACKS,
)
from workflows.builder_base.builder_base_runtime import should_run_builder_base
from workflows.session.farming_cycle import (
    FarmingCycleResult,
    evaluate_storage_completion,
)


class CycleEnd(Enum):
    SHUTDOWN = "shutdown"
    SWITCHED = "switched"
    FAILED = "failed"


@dataclass(frozen=True)
class CycleOutcome:
    """Why the session's cycles ended. ``reason`` is set for a shutdown."""

    end: CycleEnd
    reason: str = ""


_FAILED = CycleOutcome(CycleEnd.FAILED)
_SWITCHED = CycleOutcome(CycleEnd.SWITCHED)
# Builder Base spam: start the loop again without resting or switching.
_NEXT_BATCH = object()


@dataclass(frozen=True)
class CycleSettings:
    """Saved per-account choices that shape a cycle."""

    home_base_spam: bool = False
    builder_base_visit: bool = True
    builder_base_attacks: bool = True
    builder_base_spam: bool = False
    clan_capital_collection: bool = True
    force_star_bonus_when_full: bool = True
    rest_min_minutes: int = 1
    rest_max_minutes: int = 2
    attack_ranges: dict = field(default_factory=dict)

    @classmethod
    def from_account(cls, account_state, modules):
        rest = (
            account_state.get("settings", {}).get("cycle_rest", {})
            if isinstance(account_state, dict)
            and isinstance(account_state.get("settings"), dict)
            else {}
        )
        return cls(
            home_base_spam=modules.get("home_base_spam_attacks", False),
            builder_base_visit=modules.get("builder_base_visit", True),
            builder_base_attacks=modules.get("builder_base_attacks", True),
            builder_base_spam=modules.get("builder_base_spam_attacks", False),
            clan_capital_collection=modules.get("clan_capital_collection", True),
            force_star_bonus_when_full=modules.get(
                "force_star_bonus_when_full", True
            ),
            rest_min_minutes=rest.get("min_minutes", 1),
            rest_max_minutes=rest.get("max_minutes", 2),
            attack_ranges=account_state.get("settings", {}).get("attack_ranges", {}),
        )


@dataclass(frozen=True)
class CycleActions:
    """Workflow and device calls supplied by the composition root."""

    # Takes home_attack_target, initial_attacks_completed, resume_incomplete.
    run_farming_cycle: Callable
    run_builder_base: Callable
    collect_clan_capital: Callable
    # Takes "startup" or "cycle" for the log. Returns None when off for this worker.
    run_crafting: Callable
    capture_frame: Callable
    read_resources: Callable
    save_resource_report: Callable
    save_builder_return_report: Callable
    mark_camera_prepared: Callable
    mark_camera_unprepared: Callable
    recover_screen: Callable
    recover_resource_check: Callable
    recovery_latched: Callable
    require_gameplay_allowed: Callable
    wait_if_paused: Callable
    # Returns the slot to switch to, or None to rest on this account.
    next_account: Callable
    switch_account: Callable
    commit_switch: Callable
    stop_game: Callable
    restart_game: Callable
    randint: Callable
    sleep: Callable
    # None without a Dashboard.
    refresh_village_status: Callable | None = None


class SessionCycle:
    """Run checkpointed cycles until a stop, a switch, or an unsafe result."""

    def __init__(
        self, *, actions, settings, account_state, save_account_state,
        shutdown_event, requested_stop_reason, home_village_state,
        progress_callback=None,
    ):
        self._actions = actions
        self._settings = settings
        self._account_state = account_state
        self._save_account_state = save_account_state
        self._shutdown_event = shutdown_event
        self._requested_stop_reason = requested_stop_reason
        self._home_village_state = home_village_state
        self._progress_callback = progress_callback
        self._cycle_number = 0
        self._start_status_checked = False
        # One per account session. A relaunch after a rest does not reset it.
        self._startup_crafting_pending = True

    def run(self):
        while True:
            outcome = self._run_cycle()
            if outcome is not None:
                return outcome

    def _run_cycle(self):
        """Run one pass. Return None when the loop should start another."""
        try:
            self._actions.wait_if_paused()
        except WorkflowCancelled:
            return self._shutdown()
        if self._shutdown_event.is_set():
            return self._shutdown()

        progress, resuming = self._begin_cycle()

        outcome = self._refresh_status_before_farming(progress)
        if outcome is not None:
            return outcome

        result = self._run_home_village(progress, resuming)
        if isinstance(result, CycleOutcome):
            return result
        logging.info(
            "[FARMING RESULT] completed=%s safety_stopped=%s "
            "attacks=%d batches=%d storage_full=%s reason=%s",
            result.completed,
            result.safety_stopped,
            result.attacks_completed,
            result.batches_completed,
            result.storage_full,
            result.stop_reason,
        )
        if not should_run_builder_base(result):
            logging.error(
                "[OVERALL CYCLE] Home Village cycle did not finish safely; "
                "skipping Builder Base and stopping."
            )
            return _FAILED

        if (
            self._settings.home_base_spam
            and progress.get("stage") == "home_village"
            and not result.storage_full
        ):
            self._start_home_spam_batch(progress)
            return None

        home_village_finished = progress.get("stage") == "home_village"
        outcome = self._leave_home_village(progress)
        if outcome is not None:
            return outcome
        # A resumed Builder Base visit or a spam batch starts after this point.
        if home_village_finished:
            outcome = self._run_crafting("cycle")
            if outcome is not None:
                return outcome

        if self._settings.builder_base_visit:
            outcome = self._visit_builder_base(progress)
            if outcome is _NEXT_BATCH:
                return None
            if outcome is not None:
                return outcome
        else:
            logging.info(
                "[BUILDER BASE] Visit module is disabled for account %s; "
                "skipping this cycle.",
                self._account_state.get("account_id"),
            )

        for step in (self._check_resources_after_return, self._collect_clan_capital):
            outcome = step()
            if outcome is not None:
                return outcome

        self._complete_cycle(progress, result)
        if self._shutdown_event.is_set():
            return self._shutdown()
        return self._switch_account() or self._rest_and_restart()

    # Outcomes and checkpoints

    def _shutdown(self, reason=None):
        return CycleOutcome(
            CycleEnd.SHUTDOWN,
            self._requested_stop_reason if reason is None else reason,
        )

    def _checkpointed_shutdown(self, reason=None):
        """Close the open operation checkpoint, then report the shutdown."""
        if self._progress_callback is not None:
            self._progress_callback("shutdown_completed")
        return self._shutdown(reason)

    def _recover_or_shutdown(self, exc):
        """Recover the screen. Return an outcome only if Stop interrupted it."""
        try:
            self._actions.recover_screen(exc)
        except WorkflowCancelled:
            if self._shutdown_event.is_set():
                return self._checkpointed_shutdown()
            raise
        return None

    def _cancel_reason(self, exc):
        return (
            self._requested_stop_reason if self._shutdown_event.is_set() else str(exc)
        )

    def _save(self):
        if self._save_account_state is not None:
            self._save_account_state(self._account_state)

    # Home Village

    def _choose_attack_target(self, base):
        limits = self._settings.attack_ranges.get(base, DEFAULT_ATTACK_RANGES[base])
        minimum, maximum = limits["min_attacks"], limits["max_attacks"]
        return (
            minimum if minimum == maximum
            else self._actions.randint(minimum, maximum)
        )

    def _begin_cycle(self):
        """Resume the saved cycle, or choose targets and save a new one."""
        progress = self._account_state.setdefault(
            "cycle_progress",
            {
                "status": "idle",
                "stage": "idle",
                "home_attacks_used": 0,
                "home_attack_target": DEFAULT_CYCLE_ATTACKS,
                "home_attack_in_progress": False,
            },
        )
        resuming = progress.get("status") in {"running", "interrupted"}
        if not resuming:
            progress.update(
                {
                    "status": "running",
                    "stage": "home_village",
                    "home_attacks_used": 0,
                    "home_attack_target": (
                        MAX_CYCLE_ATTACKS
                        if self._settings.home_base_spam
                        else self._choose_attack_target("home_village")
                    ),
                    "home_attack_in_progress": False,
                }
            )
            builder_state = self._account_state.get("builder_base")
            if isinstance(builder_state, dict) and builder_state.get("status") not in {
                "running", "interrupted", "indeterminate",
            }:
                self._reset_builder_visit(
                    builder_state,
                    MAX_CYCLE_ATTACKS
                    if self._settings.builder_base_spam
                    else self._choose_attack_target("builder_base"),
                )
            self._save()
        else:
            logging.warning(
                "[CYCLE RESUME] Continuing saved cycle at stage=%s, "
                "Home attacks used=%d/%d.",
                progress.get("stage"),
                progress.get("home_attacks_used", 0),
                progress["home_attack_target"],
            )

        self._cycle_number += 1
        logging.info(
            "[OVERALL CYCLE] Starting cycle %d. Home target=%d, "
            "Builder Base target=%s.",
            self._cycle_number,
            progress["home_attack_target"],
            self._account_state.get("builder_base", {}).get("attack_target")
            if self._settings.builder_base_visit else "visit disabled",
        )
        return progress, resuming

    def _refresh_status_before_farming(self, progress):
        if (
            progress.get("stage") == "builder_base"
            or self._actions.refresh_village_status is None
            or self._start_status_checked
        ):
            return None
        try:
            self._actions.refresh_village_status("pre_farming")
            if self._shutdown_event.is_set():
                raise WorkflowCancelled(
                    "Stopped after pre-farming village status check."
                )
            # The status panels can shift the map. Force the next resource
            # collection to run its two-gesture Home Village zoom-out.
            self._actions.mark_camera_unprepared()
        except WorkflowCancelled:
            return self._checkpointed_shutdown()
        self._start_status_checked = True
        return None

    def _run_home_village(self, progress, resuming):
        """Return the farming result, or an outcome that ends the session."""
        attack_target = progress["home_attack_target"]
        if progress.get("stage") == "builder_base":
            outcome = self._run_startup_crafting()
            if outcome is not None:
                return outcome
            return FarmingCycleResult(
                completed=True,
                safety_stopped=False,
                stop_reason="Resuming after the Home Village phase completed.",
                attacks_completed=progress.get("home_attacks_used", 0),
                batches_completed=0,
                batch_target=attack_target,
                storage_full=False,
            )

        try:
            storage = self._read_storage("cycle_resource_precheck")
        except WorkflowCancelled:
            return self._checkpointed_shutdown()
        except Exception:
            logging.exception(
                "[CYCLE RESOURCE CHECK] Home Village precheck failed; "
                "stopping safely before attacks."
            )
            return _FAILED

        # Before the full-storage check, so full storages do not skip it.
        outcome = self._run_startup_crafting()
        if outcome is not None:
            return outcome

        force_star_bonus = self._settings.force_star_bonus_when_full
        if (
            storage.all_full
            and progress.get("home_attacks_used", 0) == 0
            and not force_star_bonus
        ):
            logging.info(
                "[FARMING] Home Village resources are full; skipping "
                "Star Bonus and Home Village attacks this cycle."
            )
            return FarmingCycleResult(
                completed=True,
                safety_stopped=False,
                stop_reason=(
                    "Home Village storages confirmed full; skipping this "
                    "cycle's Home Village attacks."
                ),
                attacks_completed=0,
                batches_completed=0,
                batch_target=attack_target,
                storage_full=True,
            )

        try:
            return self._actions.run_farming_cycle(
                home_attack_target=attack_target,
                initial_attacks_completed=progress.get("home_attacks_used", 0),
                # Spam mode ends as soon as a reliable full-storage
                # reading appears, even if that interrupts a batch.
                resume_incomplete=(
                    resuming
                    and not self._settings.home_base_spam
                    and not (force_star_bonus and storage.all_full)
                ),
            )
        except ScreenRecoveryRequired as exc:
            raise RuntimeError(
                "Screen recovery escaped the farming-cycle recovery boundary."
            ) from exc
        except WorkflowCancelled as exc:
            if exc.executed_taps is not None and self._progress_callback is not None:
                self._progress_callback(
                    "deployment_cancelled",
                    exc.executed_taps,
                    indeterminate=exc.indeterminate,
                )
            return self._checkpointed_shutdown(self._cancel_reason(exc))

    def _start_home_spam_batch(self, progress):
        # Run another bounded, checkpointed batch on this same base.
        # The resource check after each attack decides when to advance.
        progress.update(
            {
                "status": "running",
                "stage": "home_village",
                "home_attacks_used": 0,
                "home_attack_target": MAX_CYCLE_ATTACKS,
                "home_attack_in_progress": False,
            }
        )
        self._save()
        logging.info(
            "[HOME BASE SPAM] Resources are not all full; starting "
            "another checkpointed batch on %s.",
            self._account_state.get("account_id"),
        )

    def _leave_home_village(self, progress):
        """Refresh the Dashboard and save that Home Village is finished."""
        if progress.get("stage") != "home_village":
            return None
        if self._actions.refresh_village_status is not None:
            try:
                self._actions.refresh_village_status("post_farming")
            except WorkflowCancelled:
                return self._checkpointed_shutdown()
            self._start_status_checked = False
        if progress.get("stage") == "home_village":
            progress["stage"] = "builder_base"
            progress["home_attack_in_progress"] = False
            self._save()
        return None

    def _run_startup_crafting(self):
        if not self._startup_crafting_pending:
            return None
        self._startup_crafting_pending = False
        return self._run_crafting("startup")

    def _run_crafting(self, when):
        """Craft once. A problem recovers Home Village but is never retried."""
        if self._shutdown_event.is_set():
            return None  # The next step handles Stop.
        try:
            result = self._actions.run_crafting(when)
            if result is None:
                return None
            if result.at_home:
                # Crafting can move the map. Zoom out before collecting resources.
                self._actions.mark_camera_unprepared()
                return None
            lost = ScreenRecoveryRequired(f"Crafting: {result.reason}")
        except ScreenRecoveryRequired as exc:
            # A subclass of WorkflowCancelled, so it must be handled first.
            lost = exc
        except WorkflowCancelled:
            return self._checkpointed_shutdown()
        except Exception as exc:
            logging.exception("[CRAFTING] Unexpected failure.")
            lost = ScreenRecoveryRequired(f"Crafting failed: {exc}")
        if self._shutdown_event.is_set():
            return self._checkpointed_shutdown()
        logging.warning(
            "[CRAFTING] Recovering Home Village; not retrying this cycle: %s", lost
        )
        return self._recover_or_shutdown(lost)

    def _read_storage(self, checkpoint):
        """Read storage state; recover once if the screen or reading is unclear."""
        for attempt in range(1, 3):
            if self._shutdown_event.is_set():
                raise WorkflowCancelled(
                    "Cycle stopped before Home Village resource check."
                )
            try:
                frame = self._actions.capture_frame(checkpoint)
                hud = self._actions.read_resources(frame)
            except ScreenRecoveryRequired as exc:
                # This is also a WorkflowCancelled, so callers would report a
                # lost screen as a requested stop if it left this method.
                if self._shutdown_event.is_set():
                    raise
                if attempt == 2:
                    raise RuntimeError(
                        "Home Village screen was lost after the one recovery "
                        f"attempt for this check: {exc}"
                    ) from exc
                logging.warning(
                    "[CYCLE RESOURCE CHECK] Screen lost; recovering before "
                    "retry: %s", exc,
                )
                self._actions.recover_screen(exc)
                continue
            completion = evaluate_storage_completion(hud)
            summary = {
                name: {
                    "status": getattr(reading.bar, "status", None),
                    "fill_ratio": getattr(reading.bar, "fill_ratio", None),
                    "confidence": getattr(reading.bar, "confidence", None),
                    "reason": getattr(reading.bar, "reason", ""),
                }
                for name, reading in getattr(hud, "resources", {}).items()
            }
            logging.info(
                "[CYCLE RESOURCE CHECK] checkpoint=%s attempt=%d/2 "
                "Home Village status=%s all_full=%s reliable=%s reason=%s",
                checkpoint,
                attempt,
                summary,
                completion.all_full,
                completion.reliable,
                completion.reason,
            )
            if completion.reliable:
                return completion

            self._actions.save_resource_report(
                frame=frame,
                hud=hud,
                completion=completion,
                checkpoint=checkpoint,
                attempt=attempt,
                recovery_action=(
                    "Restart Clash of Clans and retry the resource check"
                    if attempt == 1
                    else "Recovery already attempted; stop safely"
                ),
            )
            if attempt == 2:
                raise RuntimeError(
                    "Home Village resource fullness remains uncertain after "
                    "one recovery attempt: " + completion.reason
                )

            logging.warning(
                "[CYCLE RESOURCE CHECK] Readings are uncertain; restarting "
                "Clash of Clans and retrying once."
            )
            self._actions.recover_resource_check()
            logging.info(
                "[CYCLE RESOURCE CHECK] Recovery verified Home Village; "
                "re-reading resources before farming."
            )
        raise RuntimeError("Home Village resource check exited unexpectedly.")

    # Builder Base

    @staticmethod
    def _reset_builder_visit(builder_state, attack_target):
        builder_state.update(
            status="idle",
            attack_target=attack_target,
            attacks_completed=0,
            attacks_used=0,
            current_attack=0,
            last_known_stage=None,
            indeterminate=False,
            started_at=None,
            ended_at=None,
        )

    def _visit_builder_base(self, progress):
        """Return None to continue, ``_NEXT_BATCH``, or an ending outcome."""
        if self._shutdown_event.is_set():
            return self._shutdown()
        outcome = self._require_builder_base_allowed()
        if outcome is not None:
            return outcome
        progress["stage"] = "builder_base"
        self._save()

        while True:
            try:
                result = self._actions.run_builder_base()
            except ScreenRecoveryRequired as exc:
                self._actions.recover_screen(exc)
                continue
            except WorkflowCancelled:
                return self._checkpointed_shutdown()

            # Some Builder Base helpers convert a failed screen capture
            # into an indeterminate result. Honor a confirmed connection
            # loss latch before interpreting that result or issuing more
            # gameplay actions.
            if self._actions.recovery_latched():
                self._actions.recover_screen(
                    ScreenRecoveryRequired(
                        "Connection Lost dialog was detected during "
                        "the Builder Base workflow."
                    )
                )
                continue
            break

        logging.info(
            "[BUILDER BASE RESULT] completed=%s safety_stopped=%s "
            "verified=%d used=%d/%d status=%s reason=%s",
            result.completed,
            result.safety_stopped,
            result.attacks_completed,
            getattr(result, "attacks_used", result.attacks_completed),
            result.attack_target,
            result.status,
            result.reason,
        )
        if self._shutdown_event.is_set():
            return self._checkpointed_shutdown()

        return_recovered = False
        if (
            result.status == "interrupted"
            and result.attacks_used >= result.attack_target
            and result.reason
            == "Builder Base visit finished, but Home Village was not verified."
        ):
            self._recover_builder_return(result)
            return_recovered = True

        if (
            self._settings.builder_base_spam
            and self._settings.builder_base_attacks
            and result.completed
            and not result.safety_stopped
            and not result.resources_full
        ):
            self._start_builder_spam_batch(progress)
            return _NEXT_BATCH
        if (not result.completed or result.safety_stopped) and not return_recovered:
            return _FAILED
        return None

    def _require_builder_base_allowed(self):
        """Recover once if the screen monitor still blocks gameplay."""
        for attempt in range(1, 3):
            try:
                self._actions.require_gameplay_allowed("Builder Base visit")
                return None
            except ScreenRecoveryRequired as exc:
                # A subclass of WorkflowCancelled, so it must be handled first.
                if self._shutdown_event.is_set():
                    return self._checkpointed_shutdown()
                if attempt == 2:
                    logging.exception(
                        "[BUILDER BASE] Gameplay is still blocked after recovery; "
                        "stopping before the visit."
                    )
                    return _FAILED
                logging.warning(
                    "[BUILDER BASE] Recovering before the visit: %s", exc
                )
                outcome = self._recover_or_shutdown(exc)
                if outcome is not None:
                    return outcome
            except WorkflowCancelled:
                return self._checkpointed_shutdown()
        return None

    def _recover_builder_return(self, result):
        """Relaunch to Home Village after every attack slot was already used."""
        self._actions.save_builder_return_report(result)
        logging.warning(
            "[BB RETURN] All configured Builder Base attack slots were consumed "
            "(%d/%d; %d results verified). Relaunching CoC to restore Home Village, "
            "then continuing this cycle without replaying used attacks.",
            result.attacks_used,
            result.attack_target,
            result.attacks_completed,
        )
        self._actions.recover_screen(
            ScreenRecoveryRequired(
                "Builder Base boat/return verification failed after all "
                "configured attacks were verified."
            )
        )
        self._account_state["builder_base"].update(
            {
                "status": "completed",
                "last_known_stage": "return_home_recovered",
                "indeterminate": False,
                "ended_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        self._save()
        logging.warning(
            "[BB RETURN] Home Village verified after relaunch. "
            "Continuing with post-cycle checks; completed attacks will not repeat."
        )

    def _start_builder_spam_batch(self, progress):
        # The finite batch has ended safely. Reset only the Builder
        # Base visit progress and repeat it without re-running the
        # configured Home Base cycle.
        self._reset_builder_visit(
            self._account_state["builder_base"], MAX_CYCLE_ATTACKS,
        )
        progress["status"] = "running"
        progress["stage"] = "builder_base"
        progress["home_attack_in_progress"] = False
        self._save()
        logging.info(
            "[BUILDER BASE SPAM] Storages are not both full; "
            "starting another checkpointed batch on %s.",
            self._account_state.get("account_id"),
        )

    # Closing steps

    def _check_resources_after_return(self):
        try:
            # Refresh Home Village status after the optional Builder Base
            # visit/return and before the cycle rest.
            self._read_storage("cycle_resource_post_return")
        except WorkflowCancelled:
            return self._checkpointed_shutdown()
        except Exception:
            logging.exception(
                "[CYCLE RESOURCE CHECK] Post-cycle Home Village check "
                "failed; stopping safely before resting."
            )
            return _FAILED
        return None

    def _collect_clan_capital(self):
        # Clan Capital claims are a separate post-cycle step: they run whether
        # Builder Base was visited or skipped, and before account rotation/rest.
        if not self._settings.clan_capital_collection:
            logging.info(
                "[CLAN CAPITAL] Collection disabled for account %s; skipping.",
                self._account_state.get("account_id"),
            )
            return None
        for attempt in range(1, 3):
            try:
                result = self._actions.collect_clan_capital()
                logging.info(
                    "[CLAN CAPITAL RESULT] status=%s found=%d confirmed=%d "
                    "unconfirmed=%d reason=%s",
                    result.status,
                    result.collect_buttons_found,
                    result.collect_taps_confirmed,
                    result.collect_taps_unconfirmed,
                    result.reason,
                )
                break
            except ScreenRecoveryRequired as exc:
                # A subclass of WorkflowCancelled, so it must be handled first.
                if self._shutdown_event.is_set():
                    return self._checkpointed_shutdown()
                if attempt == 1:
                    logging.warning(
                        "[CLAN CAPITAL] Recovering before retry: %s", exc
                    )
                    outcome = self._recover_or_shutdown(exc)
                    if outcome is not None:
                        return outcome
                    continue
                logging.exception(
                    "[CLAN CAPITAL] Could not complete safely after recovery; "
                    "stopping before account switch or rest."
                )
                return _FAILED
            except WorkflowCancelled:
                return self._checkpointed_shutdown()
            except Exception:
                logging.exception(
                    "[CLAN CAPITAL] Unexpected collection failure; stopping "
                    "before account switch or rest."
                )
                return _FAILED
        return None

    def _complete_cycle(self, progress, farming_result):
        if (
            farming_result.completed
            and not farming_result.safety_stopped
            and self._progress_callback is not None
        ):
            self._progress_callback("operation_completed")

        # If Builder Base is disabled, operation_completed still closes the
        # cycle. Ensure cycle state is durable before resting/relaunching.
        if progress.get("stage") != "complete":
            progress["status"] = "completed"
            progress["stage"] = "complete"
            progress["home_attack_in_progress"] = False
            self._save()

    def _switch_account(self):
        """Load the next enabled account. Return None when there is none."""
        target = self._actions.next_account()
        if target is None:
            return None
        logging.info(
            "[OVERALL CYCLE] Cycle %d finished. Switching to %s.",
            self._cycle_number, target,
        )
        try:
            self._actions.wait_if_paused()
            self._actions.switch_account(target)
        except WorkflowCancelled:
            if self._shutdown_event.is_set():
                return self._shutdown()
            raise
        self._actions.commit_switch(target)
        return _SWITCHED

    def _rest_and_restart(self):
        """Rest with the game stopped, then restart it for the next cycle."""
        rest_minutes = self._actions.randint(
            self._settings.rest_min_minutes, self._settings.rest_max_minutes,
        )
        logging.info(
            "[OVERALL CYCLE] Cycle %d finished. Force-stopping Clash of "
            "Clans, then resting for %d minute(s) before the next check.",
            self._cycle_number,
            rest_minutes,
        )
        try:
            self._actions.wait_if_paused()
            self._actions.stop_game()
            self._rest(rest_minutes * 60)
            self._actions.wait_if_paused()
            startup_result = self._actions.restart_game()
        except WorkflowCancelled as exc:
            return self._checkpointed_shutdown(self._cancel_reason(exc))
        except Exception:
            logging.exception(
                "[OVERALL CYCLE] Restart after rest failed; "
                "stopping safely."
            )
            return _FAILED

        state = getattr(startup_result, "state", None)
        if state != self._home_village_state:
            logging.error(
                "[OVERALL CYCLE] Restart did not verify Home Village; "
                "stopping before another cycle. state=%s",
                state,
            )
            return _FAILED
        self._actions.mark_camera_prepared()
        logging.info(
            "[OVERALL CYCLE] Restart complete; Home Village verified. "
            "Rechecking enabled base resources."
        )
        return None

    def _rest(self, duration_seconds):
        """Sleep in one-second steps so a stop request is noticed quickly."""
        remaining = float(duration_seconds)
        while True:
            if self._shutdown_event.is_set():
                raise WorkflowCancelled(
                    "Cycle rest interrupted by console shutdown."
                )
            if remaining <= 0:
                return
            interval = min(1.0, remaining)
            self._actions.sleep(interval)
            remaining -= interval
