"""Active experiment settings.

Other modules import this file. load() copies one configs/<name>.py onto it.
Importing config loads the first NT-Xent proxy, which is the default run.
"""

import importlib.util
import os
from pathlib import Path

# Leading underscore keeps load() from deleting this. It is unset unless a process opts in.
_OFFICIAL_TEST_ENV = "PART_B_OFFICIAL_TEST"

_config_dir = Path(__file__).resolve().parent / "configs"


def load(name):
    """Load configs/<name>.py and copy its uppercase settings onto this module."""
    path = _config_dir / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"No experiment config at {path}")
    spec = importlib.util.spec_from_file_location(f"configs.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    incoming = {key: value for key, value in vars(module).items() if key.isupper()}
    # Private names such as _config_dir stay. A later config must not keep
    # uppercase settings that the new file does not define.
    stale = [
        key
        for key in list(globals())
        if key.isupper() and not key.startswith("_") and key not in incoming
    ]
    for key in stale:
        del globals()[key]
    globals().update(incoming)
    return module


load("b1_ntxent_t0p07")


def official_test_opt_in():
    """True only when this process was started with the explicit test opt-in."""
    return os.environ.get(_OFFICIAL_TEST_ENV) == "1"


def require_official_test():
    """Refuse the official test split unless this run opted in.

    ALLOW_TEST stays false on the saved configs. The opt-in is the environment
    variable PART_B_OFFICIAL_TEST=1, which official_test.py sets only with
    --confirm-official-test. A normal evaluate.py or train.py command does not.
    """
    if bool(globals().get("ALLOW_TEST", False)) or official_test_opt_in():
        return
    name = globals().get("EXPERIMENT_NAME", "this experiment")
    raise PermissionError(
        f"{name} is not approved for the official test split. "
        "ALLOW_TEST is false. Official test evaluation is disabled unless "
        "PART_B_OFFICIAL_TEST=1 is set by python official_test.py --confirm-official-test."
    )
