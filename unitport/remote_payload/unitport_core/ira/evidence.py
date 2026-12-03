"""Single digest/validation implementation shared by discovery and consumers."""
import hashlib
import json


class EvidenceError(ValueError):
    pass


def snapshot_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate_snapshot(snapshot: dict) -> None:
    if not isinstance(snapshot, dict) or snapshot.get("schema") != "unitport/discovery@1":
        raise EvidenceError("IRA-33: unknown discovery schema")
    if snapshot.get("sha256") != snapshot_digest({k: v for k, v in snapshot.items() if k != "sha256"}):
        raise EvidenceError("IRA-33: discovery snapshot changed; rediscover the asset")
    for kind in ("dofs", "bodies"):
        records = snapshot.get(kind)
        if not isinstance(records, list):
            raise EvidenceError(f"IRA-33: discovery needs {kind}")
        if any(not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"] for r in records):
            raise EvidenceError(f"IRA-33: {kind} requires physical identities")
        ids = [r["id"] for r in records]
        if len(ids) != len(set(ids)):
            raise EvidenceError(f"IRA-33: duplicate physical identity in {kind}: {ids}")
