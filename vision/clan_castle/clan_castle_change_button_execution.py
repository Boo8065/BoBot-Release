from collections.abc import Callable
from typing import Any

from vision.clan_castle.clan_castle_change_button_detector import (
    detect_clan_castle_change_button,
)


def detect_and_tap_clan_castle_change_button(
    image: Any,
    *,
    card_bounds: tuple[int, int, int, int],
    tap_callback: Callable[[int, int], None],
):
    """Detect the CC Change Troops arrow and tap its full-screen center.

    The callback is invoked only after the detector confirms a valid center.
    """
    result = detect_clan_castle_change_button(
        image,
        card_bounds=card_bounds,
    )

    if not result.detected or result.center is None:
        raise RuntimeError(
            "Clan Castle Change Troops arrow was not detected: "
            + result.reason
        )

    x, y = result.center
    if (
        type(x) is not int
        or type(y) is not int
        or x < 0
        or y < 0
    ):
        raise RuntimeError(
            "Clan Castle Change Troops detector returned invalid "
            "tap coordinates."
        )

    tap_callback(x, y)
    return result
