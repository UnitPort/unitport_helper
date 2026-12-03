# -*- coding: utf-8 -*-
"""unitport 鈥?UnitPort local helper (headless daemon).

Package-level constants shared across modules. Keep this import cheap: NO heavy
third-party imports here (websockets etc. are imported lazily where used) so that
``config`` / ``doctor`` / ``capabilities`` stay usable even in a broken env.

Authoritative design: ``knowledges/local_helper_design.md`` (LH-D1鈥6, C10/C11).
"""

__version__ = "0.0.160"

# Wire / schema identifiers 鈥?must match the design doc and the cloud edge.
CAPABILITIES_SCHEMA = "unitport.helper.capabilities@1"  # design 搂5
PROTOCOL_VERSION = 1  # envelope { v, kind, id, verb, run_id?, payload, ts } 搂2

# Cloud edge (Cloudflare Workers, design 搂11). Overridable via config.toml
# [cloud].base_url or the UNITPORT_BASE_URL env var 鈥?never hard-required here.
# Points at the live relay so a fresh `pipx install unitport` + `unitport login`
# works with zero config; retarget when svc.unitport.ai fronts the relay.
DEFAULT_BASE_URL = "https://relay.unitport.ai"

__all__ = [
    "__version__",
    "CAPABILITIES_SCHEMA",
    "PROTOCOL_VERSION",
    "DEFAULT_BASE_URL",
]
