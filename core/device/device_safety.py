import os


DEVICE_INTERACTION_ENV = "BOBOT_ENABLE_DEVICE_INTERACTION"


def require_device_interaction_enabled(operation: str) -> None:
    """Refuse direct device operations unless the master opt-in is explicit."""
    if os.environ.get(DEVICE_INTERACTION_ENV) != "1":
        raise RuntimeError(
            "[SAFETY] Device interaction disabled; refusing "
            f"{operation}. Set {DEVICE_INTERACTION_ENV}=1 to permit it."
        )
