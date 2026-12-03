"""Body-address lookup for compiler consumers; semantic queries use core tags."""
from dataclasses import dataclass

from .address import AddressError, parse_address
from .model import validate_structure
from .sensors import capability_evidence

# Compiler body categories are the legacy plural names; each reads one core tag.
_CATEGORY_TAGS = {
    "base": "base", "hips": "hip", "thighs": "thigh", "calves": "knee", "knees": "knee",
    "ankles": "ankle", "shoulders": "shoulder", "elbows": "elbow", "wrists": "wrist",
    "hands": "hand", "fingers": "finger", "head": "head", "neck": "neck", "waist": "waist",
    "torso": "torso", "pelvis": "pelvis", "trunk": "trunk_segment", "sensors": "sensor_mount",
}
_ENDPOINT_CATEGORIES = ("feet", "contact.endpoint")


@dataclass(frozen=True)
class BodyReference:
    role_id: str
    category: str
    label: str
    position: str
    body: str
    auto_from_asset: bool = False
    manual: bool = True
    resolved: bool = True


class AddressBodyMapper:
    """Compatibility method names over addresses; no family vocabulary slots."""
    def __init__(self, document: dict, format: str):
        registry = validate_structure(document)
        self.document, self.format = document, format
        self._rows = {a: r for a, r in document["bodies"].items() if format in r["bindings"]}
        self._roles = {a: BodyReference(a, "body", a, parse_address(a, components=registry.names).instance,
                                      r["bindings"][format]["name"]) for a, r in self._rows.items()}
        self._capabilities = capability_evidence(document, format=format)

    def get_category_roles(self, category: str) -> list[str]:
        if category in self._roles:
            return [category]
        if category in _ENDPOINT_CATEGORIES:
            return list(self._capabilities.get("contact.endpoint", []))
        tag = category if category.startswith("core:") else "core:" + _CATEGORY_TAGS.get(category, category)
        return sorted(a for a, r in self._rows.items() if tag in r.get("tags", []))

    def get_category_bodies(self, category: str) -> list[str]:
        return [self._roles[a].body for a in self.get_category_roles(category)]

    def get(self, address: str) -> BodyReference | None:
        if address in self._roles:
            return self._roles[address]
        matches = self.get_category_roles(address)
        if len(matches) > 1:
            raise AddressError("IRA-38", f"{address}: query has multiple body addresses {matches}; select one explicitly")
        return self._roles[matches[0]] if matches else None

    def category_carrier_roles(self, category: str) -> list[str]:
        # A contact endpoint without core:foot is the limb segment carrying the
        # contact geometry, so its own frame is not the foot's. A tagged body
        # of any other category is that part itself and never a stand-in.
        if category not in _ENDPOINT_CATEGORIES:
            return []
        return [a for a in self.get_category_roles(category)
                if "core:foot" not in self._rows[a].get("tags", [])]

    def alias_role_for(self, address: str) -> None:
        return None

    def all_resolved(self, required_only: bool = True) -> bool:
        # Presence of mapped bodies is an address lookup property. Physical
        # completeness/training readiness remains the independent compile gate.
        return bool(self._roles) and not self.document.get("unresolved")

    def unresolved_roles(self, required_only: bool = True) -> list[str]:
        return [str(r) for r in self.document.get("unresolved", [])]

    def unmapped_bodies(self) -> list[str]:
        known = {r["bindings"][self.format]["body_id"] for r in self._rows.values()}
        snapshot = self.document.get("discovery", {}).get(self.format, {})
        return [r["name"] for r in snapshot.get("bodies", []) if r["id"] not in known]

    @property
    def roles(self):
        return list(self._roles.values())

    @property
    def body_names(self):
        return [r.body for r in self._roles.values()]

    @property
    def family(self):
        return "generic"  # presentation-only legacy property

    @property
    def categories_present(self):
        return {t for r in self._rows.values() for t in r.get("tags", [])}

    def to_dict(self):
        return {"schema": "unitport/ira_bodies@1", "format": self.format, "bodies": self._rows}
