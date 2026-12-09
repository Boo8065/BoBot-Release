"""Show or hide the assigned emulator's top-level Windows window."""

import ctypes
from ctypes import wintypes
import os
import re


def _normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _matching_windows(instance):
    if os.name != "nt":
        raise RuntimeError("Emulator window visibility is only available on Windows.")

    user = ctypes.windll.user32
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user.IsWindow.argtypes = (wintypes.HWND,)
    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    user.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)

    identifiers = {
        _normalize(value)
        for value in (getattr(instance, "name", ""), getattr(instance, "window_tag", None))
        if value
    }
    if not identifiers:
        return user, []

    matches = []

    @callback_type
    def visit(hwnd, _):
        buffer = ctypes.create_unicode_buffer(512)
        user.GetWindowTextW(hwnd, buffer, len(buffer))
        title = _normalize(buffer.value)
        if title and any(title == item or (len(item) >= 5 and item in title) for item in identifiers):
            matches.append(hwnd)
        return True

    user.EnumWindows(visit, 0)
    return user, matches


def get_emulator_window_visible(instance):
    """Return True/False for the assigned window, or None when it is not found."""
    user, matches = _matching_windows(instance)
    if not matches:
        return None
    return any(user.IsWindow(hwnd) and user.IsWindowVisible(hwnd) for hwnd in matches)


def set_emulator_window_visible(instance, visible):
    """Set visibility for windows whose captions identify this emulator instance."""
    user, matches = _matching_windows(instance)
    command = 9 if visible else 0  # SW_RESTORE / SW_HIDE
    changed = 0
    for hwnd in matches:
        user.ShowWindow(hwnd, command)
        expected = bool(visible)
        if user.IsWindow(hwnd) and bool(user.IsWindowVisible(hwnd)) == expected:
            changed += 1
    return changed
