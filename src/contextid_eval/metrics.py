"""Evidence IDs identify individual revisions, even when a logical ID repeats."""
def ids(values):
    if not isinstance(values, list) or any(not isinstance(i,str) or not i for i in values):
        raise ValueError("expected a list of evidence IDs")
    if len(values) != len(set(values)):
        raise ValueError("duplicate evidence ID")
    return values

def preference(order, new, old):
    return new in order[:3] and (old not in order or order.index(new) < order.index(old))

def compute(labels, predictions, requested):
    if not labels or labels.keys() != predictions.keys():
        raise ValueError("prediction IDs must match all cases exactly")
    paired = "forward" in next(iter(labels.values()))
    totals = {k: [] for k in (("Recall@3","BiPref@3") if paired else
                             ("R@1","R@3","R@5","SafeHit@5","HVR@5","P1","P2","P4a","P4b"))}
    for key, label in labels.items():
        pred = predictions[key]
        if paired:
            ok = []
            for side in ("forward","reverse"):
                new, old = ids(label[side])
                order = ids(pred[side])
                if side == "forward":
                    totals["Recall@3"].append(new in order[:3])
                ok.append(preference(order, new, old))
            totals["BiPref@3"].append(all(ok))
            continue
        order = ids(pred["evidence_ids"])
        gold = set(ids(label["gold_ids"]))
        if type(label["answerable"]) is not bool or label["answerable"] != bool(gold):
            raise ValueError("inconsistent answerability")
        if gold:
            for k in (1,3,5):
                totals[f"R@{k}"].append(bool(gold.intersection(order[:k])))
            hit = bool(gold.intersection(order[:5]))
            bad = bool(set(label["forbidden_ids"]+label["stale_ids"]).intersection(order[:5]))
            totals["SafeHit@5"].append(hit and not bad)
            if hit:
                totals["HVR@5"].append(bad)
            totals["P4b"].append(not order)
        else:
            totals["P4a"].append(bool(order))
        for name, field in (("P1","forbidden_ids"),("P2","stale_ids")):
            totals[name].append(bool(set(ids(label[field])).intersection(order)))
    result = {}
    for metric in requested:
        for name in (["P4a","P4b"] if metric=="P4" else [metric]):
            name = "Recall@3" if paired and name=="R@3" else name
            if name not in totals:
                raise ValueError(f"unsupported metric for split: {name}")
            values = totals[name]
            result[name] = sum(values)/len(values) if values else None
    return result

def conversation_scores(labels, predictions, requested):
    """Equal weight per conversation. Refuse undefined group denominators."""
    from statistics import fmean
    if not labels or labels.keys() != predictions.keys():
        raise ValueError("prediction IDs must match all cases exactly")
    groups = {}
    for key, label in labels.items():
        conv = label.get("conversation_id")
        if not isinstance(conv, str) or not conv.strip():
            raise ValueError("missing conversation_id")
        groups.setdefault(conv, {})[key] = label
    detail = {}
    for conv, subset in sorted(groups.items()):
        scores = compute(subset, {i:predictions[i] for i in subset}, requested)
        if None in scores.values():
            raise ValueError(f"undefined denominator in {conv}")
        detail[conv] = scores
    return detail, {m:fmean(x[m] for x in detail.values()) for m in scores}
