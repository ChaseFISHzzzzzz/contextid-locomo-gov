"""Generate per-call opaque handles. Keep the reverse map outside the retriever."""
from secrets import token_hex
from random import SystemRandom
from .schema import validate

def isolate(records, *, stateless=True):
    visible, reverse = [], {}
    for record in records:
        validate(record, stateless=stateless)
        handle = token_hex(16)
        reverse[handle] = (record["memory_id"], record.get("revision_id"))
        item = {"memory_id": handle, "text": record["text"]}
        if not stateless:
            for field in ("revision_id", "status", "sensitivity", "tombstone"):
                item[field] = record[field]
        visible.append(item)
    SystemRandom().shuffle(visible)
    return visible, reverse
