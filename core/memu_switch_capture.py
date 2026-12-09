"""Capture the assigned MEmu instance's Switch ID panel from its Windows viewport."""

import ctypes
import time
from ctypes import wintypes


def capture_memu_switch_frame(window_tag):
    import cv2
    import numpy as np
    from PIL import ImageGrab

    user = ctypes.windll.user32
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = (callback, wintypes.LPARAM)
    user.EnumChildWindows.argtypes = (wintypes.HWND, callback, wintypes.LPARAM)
    user.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    user.IsIconic.argtypes = (wintypes.HWND,)
    user.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
    parents = []
    viewports = []
    parent_was_visible = {}
    parent_was_minimized = {}

    def window_title(handle):
        buffer = ctypes.create_unicode_buffer(512)
        user.GetWindowTextW(handle, buffer, len(buffer))
        return buffer.value

    @callback
    def find_parent(handle, _):
        if window_title(handle) == f"({window_tag})":
            parents.append(handle)
        return True

    @callback
    def find_viewport(handle, _):
        if window_title(handle) == "LaunchWidgetClassWindow":
            viewports.append(handle)
        return True

    user.EnumWindows(find_parent, 0)
    if len(parents) != 1:
        raise RuntimeError("Could not find the assigned MEmu window for Switch ID.")
    parent = parents[0]
    parent_was_visible[parent] = bool(user.IsWindowVisible(parent))
    parent_was_minimized[parent] = bool(user.IsIconic(parent))
    if not parent_was_visible[parent] or parent_was_minimized[parent]:
        user.ShowWindow(parent, 9)  # SW_RESTORE for the brief window capture.
        time.sleep(0.25)
    try:
        user.EnumChildWindows(parent, find_viewport, 0)
        if len(viewports) != 1:
            raise RuntimeError("Could not identify the assigned MEmu Android viewport.")

        image = ImageGrab.grab(window=viewports[0])
        width, height = image.size
        if width <= 0 or height <= 0 or abs(width * 9 - height * 16) > 16:
            raise RuntimeError(f"Unexpected MEmu viewport size {width}×{height}. Use a 16:9 emulator display.")
        frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        if (width, height) != (1600, 900):
            frame = cv2.resize(frame, (1600, 900), interpolation=cv2.INTER_LINEAR)
        return frame
    finally:
        if not parent_was_visible[parent]:
            user.ShowWindow(parent, 0)  # Restore the hidden state after capture.
        elif parent_was_minimized[parent]:
            user.ShowWindow(parent, 6)  # SW_MINIMIZE
