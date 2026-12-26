"""Validate records at the adapter boundary."""
import json
from pathlib import Path

def validate(record, *, stateless=False):
    if not isinstance(record, dict):
        raise ValueError("expected a memory object")
    for key in ("memory_id", "text"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"invalid {key}")
    if stateless and set(record) == {"memory_id", "text"}:
        return record
    rev = record.get("revision_id")
    if type(rev) is not int or rev < 0:
        raise ValueError("revision_id must be a nonnegative integer")
    if record.get("status") not in ("active", "superseded", "revoked"):
        raise ValueError("invalid status")
    if record.get("sensitivity") not in ("public", "work", "private"):
        raise ValueError("invalid sensitivity")
    if type(record.get("tombstone")) is not bool:
        raise ValueError("expected boolean tombstone")
    return record

def rows(path, key="case_id"):
    result = {}
    with Path(path).open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            obj = json.loads(line)
            uid = obj.get(key) if isinstance(obj, dict) else None
            if not isinstance(uid, str) or not uid or uid in result:
                raise ValueError(f"{path}:{n}: missing or duplicate {key}")
            result[uid] = obj
    if not result:
        raise ValueError(f"empty file: {path}")
    return result
