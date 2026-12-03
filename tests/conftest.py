import os
import sys
from pathlib import Path

# Make the in-tree `unitport` package importable without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Pin the token store to the FILE backend for the whole suite. Tests run with
# UNITPORT_HOME pointed at a tmp dir, but the OS credential store is machine
# global — without this, running the tests would write into the developer's real
# Windows Credential Manager / Keychain and leak state between tests (and, worse,
# clobber the token of a helper actually paired on this machine).
os.environ.setdefault("UNITPORT_SECRET_BACKEND", "file")

# Trainer-side code measures the Isaac Lab generation from the installed `isaaclab`
# distribution; a developer machine's own install must not decide which generation a
# test exercises (isaaclab_targets_design.md IT-D5). Tests that need 2.3 pin it themselves.
os.environ.setdefault("UNITPORT_ISAAC_LAB_GENERATION", "il3")
