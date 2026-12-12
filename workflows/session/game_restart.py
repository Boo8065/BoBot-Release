"""Shared startup step for restarting Clash of Clans during recovery."""


def build_verified_startup(
    run_startup_once, *, home_village_state, verify=None, return_verify_result=False,
):
    """Build the startup callable for one ``run_game_recovery`` call.

    The callable relaunches the game, requires a verified Home Village, and then
    runs ``verify`` when given. It returns the startup result, or the result of
    ``verify`` when ``return_verify_result`` is true. Retries, pausing, and
    failure handling stay with the caller.
    """

    def verified_startup():
        result = run_startup_once(skip_force_stop=True)
        if getattr(result, "state", None) != home_village_state:
            raise RuntimeError(
                "Clash of Clans reopened without a verified Home Village."
            )
        if verify is None:
            return result
        verify_result = verify()
        return verify_result if return_verify_result else result

    return verified_startup
