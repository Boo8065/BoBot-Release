"""Collect free materials at the anvil, craft the affordable orders, and close.

The only taps are the free material icon, the anvil, a recognized "Craft" button, and
the window's red X, each on a freshly recognized target.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

from core.runtime.lifecycle import WorkflowCancelled
from vision.events.crafting import (
    COLLECT,
    CRAFT_LABEL,
    DONE,
    OTHER,
    READY,
    detect_craft_window,
    find_anvil,
    is_craft_button,
)

# The "Craft" label may only mean that there is nothing to collect. Set this to
# False to skip the orders whenever the label shows.
OPEN_WHEN_LABELLED = True

# The anvil may move this much between two screens.
ANVIL_DRIFT = 8

SETTLE_SECONDS = 1.0
MOVE_SETTLE_SECONDS = 2.0
STABLE_LOOKS = 4
# The game sometimes ignores a tap, so the anvil may be tapped again.
ANVIL_TAPS = 3
OPEN_ATTEMPTS = 3
ORDER_ATTEMPTS = 5
COLLECT_ATTEMPTS = 3
CRAFT_ATTEMPTS = 5
MAX_CRAFTS = 5
MAX_CLOSE_TAPS = 3
HOME_ATTEMPTS = 5

BUBBLE = "free material icon"
ANVIL = "anvil"
CRAFT = "Craft button"
CLOSE = "close"
# Refresh, Trade, Buy Craft Pass and gem buttons must never be added.
ALLOWED_TARGETS = frozenset({BUBBLE, ANVIL, CRAFT, CLOSE})

NOTHING_TO_CRAFT = "nothing to craft"
ANVIL_NOT_FOUND = "anvil not found"
ORDERS_UNCLEAR = "orders not clear"
WINDOW_NOT_OPENED = "window did not open"
ORDERS_CHECKED = "orders checked"
CRAFT_NOT_CONFIRMED = "craft not confirmed"
WINDOW_NOT_CLOSED = "window did not close"
HOME_NOT_CONFIRMED = "Home Village not confirmed"
FAILED = "check failed"
_EXPECTED = frozenset({NOTHING_TO_CRAFT, ORDERS_CHECKED})


@dataclass(frozen=True)
class CraftingResult:
    """``at_home`` is False when the caller must recover before continuing."""

    reason: str
    at_home: bool = True
    collected: bool = False
    crafted: tuple[int, ...] = ()


class _Crafting:
    def __init__(
        self, *, capture, tap, zoom_out, nudge_down, home_visible, project_dir, log,
        cancel_check, sleep,
    ):
        self._capture_frame = capture
        self._tap = tap
        self._zoom_out = zoom_out
        self._nudge_down = nudge_down
        self._home_visible = home_visible
        self._project_dir = project_dir
        self._log = log
        self._cancel_check = cancel_check
        self._sleep = sleep
        self.tapped = False
        self.collected = False
        self._icon_seen = False
        self._anvil_visible = False
        self.crafted = []
        self._last_screen = None
        self.problem_screen = None

    def _capture(self):
        self._last_screen = self._capture_frame()
        return self._last_screen

    def keep_problem_screen(self):
        """Remember the screen that caused the first problem."""
        if self.problem_screen is None:
            self.problem_screen = self._last_screen

    def run(self):
        if not self._wait_for_home():
            self.keep_problem_screen()
            return CraftingResult(HOME_NOT_CONFIRMED, at_home=False)
        self._stop_if_cancelled()
        self._zoom_out()
        self._sleep(SETTLE_SECONDS)
        anvil = self._locate_anvil()
        if anvil is None:
            self.keep_problem_screen()
            return CraftingResult(ANVIL_NOT_FOUND)
        if anvil.above == COLLECT:
            anvil = self._collect(anvil)
            if anvil is None:
                return self.close_and_confirm_home(ANVIL_NOT_FOUND)
        if anvil.above == CRAFT_LABEL and not OPEN_WHEN_LABELLED:
            return CraftingResult(NOTHING_TO_CRAFT, collected=self.collected)
        opened = self._open_window(anvil)
        result = self.close_and_confirm_home(
            self._craft_orders() if opened else WINDOW_NOT_OPENED
        )
        if result.at_home and self._icon_seen and not self.collected:
            # Tapping the anvil may have collected the materials instead.
            self._stable_anvil()
            result = replace(result, collected=self.collected)
        return result

    def _locate_anvil(self):
        """Return the anvil, or None. Move the village once if it is not visible."""
        anvil = self._stable_anvil()
        if anvil is not None:
            return anvil
        if self._anvil_visible:
            self._log("[CRAFTING] The anvil is visible but not standing still.")
            return None
        self._log(
            "[CRAFTING] Anvil not visible; moving the village down once to look again."
        )
        self._stop_if_cancelled()
        self._nudge_down()
        self._sleep(MOVE_SETTLE_SECONDS)
        return self._stable_anvil()

    def _collect(self, anvil):
        """Tap the icon once. Return the anvil from fresh screens, or None."""
        self._tap_target(BUBBLE, anvil.bubble)
        for _ in range(COLLECT_ATTEMPTS):
            self._sleep(SETTLE_SECONDS)
            latest = find_anvil(self._capture(), project_dir=self._project_dir)
            if latest is not None and latest.above != COLLECT:
                self._mark_collected()
                break
        else:
            # Full storage may keep the icon. The orders can still be checked.
            self._log(
                "[CRAFTING] The free material icon still shows; not tapping it again."
            )
        return self._stable_anvil()

    def _mark_collected(self):
        self.collected = True
        self._log("[CRAFTING] Free materials collected.")

    def _stable_anvil(self):
        """Find the anvil in the same place on two screens in a row, or None."""
        previous = steady = None
        self._anvil_visible = False
        for look in range(STABLE_LOOKS):
            if look:
                self._stop_if_cancelled()
                self._sleep(SETTLE_SECONDS)
            anvil = find_anvil(self._capture(), project_dir=self._project_dir)
            if anvil is None and previous is None and look:
                break
            self._anvil_visible |= anvil is not None
            steady = None
            if anvil is not None and previous is not None and all(
                abs(a - b) <= ANVIL_DRIFT
                for a, b in zip(previous.center, anvil.center, strict=True)
            ):
                if anvil.above == previous.above:
                    self._note_sign(anvil.above)
                    return anvil
                steady = replace(anvil, above=OTHER, bubble=None)
            previous = anvil
        # The place is certain even when the sign above keeps changing.
        return steady

    def _note_sign(self, above):
        """Only a clear "Craft" label proves that a seen icon is gone."""
        if above == COLLECT:
            self._icon_seen = True
        elif above == CRAFT_LABEL and self._icon_seen and not self.collected:
            self._mark_collected()

    def _open_window(self, anvil):
        """Tap the anvil until its window opens. Return whether it is open."""
        for attempt in range(ANVIL_TAPS):
            if attempt:
                if self._home_visible():
                    anvil = self._stable_anvil()
                else:
                    anvil = None
                if anvil is None:
                    # It may be missing because the window opened late.
                    return self._window() is not None
                self._log("[CRAFTING] The window did not open; trying the anvil again.")
            self._tap_target(ANVIL, anvil.center)
            if self._wait_for_window() is not None:
                return True
        return False

    def _window(self):
        return detect_craft_window(self._capture(), project_dir=self._project_dir)

    def _wait_for_window(self):
        for _ in range(OPEN_ATTEMPTS):
            self._stop_if_cancelled()
            self._sleep(SETTLE_SECONDS)
            window = self._window()
            if window is not None:
                return window
        return None

    def _craft_orders(self):
        """Craft the best affordable order, read every order again, and repeat."""
        while len(self.crafted) < MAX_CRAFTS:
            orders = self._stable_orders()
            if orders is None:
                return ORDERS_UNCLEAR
            self._log(f"[CRAFTING] Orders: {_describe(orders)}.")
            ready = [
                (order.points or 0, -number, order)
                for number, order in enumerate(orders, start=1)
                if order.state == READY and number not in self.crafted
            ]
            if not ready:
                break
            # Highest points first; unread points go last, from left to right.
            _, number, order = max(ready, key=lambda item: item[:2])
            self._tap_target(CRAFT, order.button)
            if not self._wait_until_done(-number):
                self._log("[CRAFTING] Craft not confirmed; skipping the rest.")
                return CRAFT_NOT_CONFIRMED
            self.crafted.append(-number)
            self._log(f"[CRAFTING] Order {-number} crafted.")
        return ORDERS_CHECKED

    def _stable_orders(self):
        """Two fresh screens must show the same orders. Return them, or None."""
        previous = None
        for _ in range(ORDER_ATTEMPTS):
            window = self._window()
            orders = window.orders if window is not None else None
            if orders is not None and orders == previous:
                return orders
            previous = orders
            self._sleep(SETTLE_SECONDS)
        return None

    def _wait_until_done(self, number):
        for _ in range(CRAFT_ATTEMPTS):
            self._sleep(SETTLE_SECONDS)
            window = self._window()
            if window is not None and window.orders[number - 1].state == DONE:
                return True
        return False

    def close_and_confirm_home(self, reason):
        """Close the window if it is open, then require Home Village."""
        if reason not in _EXPECTED:
            self.keep_problem_screen()
        for _ in range(MAX_CLOSE_TAPS):
            window = self._window()
            if window is None:
                break
            self._tap_target(CLOSE, window.close)
            self._sleep(SETTLE_SECONDS)
        else:
            if self._window() is not None:
                self.keep_problem_screen()
                return self._result(WINDOW_NOT_CLOSED, False)
        if self._wait_for_home():
            return self._result(reason, True)
        self.keep_problem_screen()
        return self._result(HOME_NOT_CONFIRMED, False)

    def _wait_for_home(self):
        for attempt in range(HOME_ATTEMPTS):
            if attempt:
                self._stop_if_cancelled()
                self._sleep(SETTLE_SECONDS)
            if self._home_visible():
                return True
        return False

    def _result(self, reason, at_home):
        return CraftingResult(reason, at_home, self.collected, tuple(self.crafted))

    def _stop_if_cancelled(self):
        if self._cancel_check is not None and self._cancel_check():
            raise WorkflowCancelled("Crafting check cancelled by Stop.")

    def _tap_target(self, target, point):
        if target not in ALLOWED_TARGETS:
            raise ValueError(f"Crafting must not tap {target!r}.")
        if target == CRAFT and not is_craft_button(point):
            raise ValueError(f"Not a Craft button position: {point}.")
        self._stop_if_cancelled()
        self.tapped = True
        self._log(f"[CRAFTING] Tapping the {target} at {point}.")
        self._tap(*point)


def _describe(orders):
    return ", ".join(
        f"{number} {order.state}"
        + (f" ({order.points} points)" if order.points else "")
        for number, order in enumerate(orders, start=1)
    )


def run_crafting_check(
    *, enabled, capture, tap, zoom_out, nudge_down, home_visible, project_dir, log,
    cancel_check=None, sleep=time.sleep, save_problem_screen=None,
):
    """Collect and craft once. Return a result, or None when off.

    ``save_problem_screen`` receives the screen that caused a problem.
    Only Stop and a lost screen reported by a callback leave as exceptions. Any
    other failure closes the window if it is open and is returned as a result.
    """
    if not enabled:
        return None
    crafting = _Crafting(
        capture=capture, tap=tap, zoom_out=zoom_out, nudge_down=nudge_down,
        home_visible=home_visible, project_dir=project_dir, log=log,
        cancel_check=cancel_check, sleep=sleep,
    )
    try:
        result = crafting.run()
    except WorkflowCancelled:
        raise
    except Exception as exc:
        log(f"[CRAFTING] Check failed: {exc}")
        crafting.keep_problem_screen()
        result = _recover(crafting, log)
    if save_problem_screen is not None and crafting.problem_screen is not None:
        try:
            save_problem_screen(crafting.problem_screen, result.reason)
        except Exception as exc:
            log(f"[CRAFTING] Could not save the screen: {exc}")
    log(
        f"[CRAFTING] Finished: {result.reason}. "
        f"Materials collected: {'yes' if result.collected else 'no'}. "
        f"Orders crafted: {', '.join(map(str, result.crafted)) or 'none'}."
    )
    return result


def _recover(crafting, log):
    if not crafting.tapped:
        return CraftingResult(FAILED)
    try:
        return crafting.close_and_confirm_home(FAILED)
    except WorkflowCancelled:
        raise
    except Exception as exc:
        log(f"[CRAFTING] Could not close the window: {exc}")
        return CraftingResult(
            FAILED, False, crafting.collected, tuple(crafting.crafted)
        )
