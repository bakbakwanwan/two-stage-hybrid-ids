from collections import Counter

import numpy as np


def score(records, judgments, ks=(1, 3, 5, 10)):
    """Macro averages over positive queries. Missing labels remain unjudged."""
    details = []
    for record in records:
        key = record["query_id"]
        labels = judgments[key]
        relevant = {k for k, v in labels.items() if v == 1}
        ids = [h["doc_id"] for h in record["hits"][:10]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate result for {key}")
        unjudged = [i for i in ids if i not in labels]
        ranks = [i for i, doc in enumerate(ids, 1) if doc in relevant]
        if record.get("error"):
            status = "system_error"
        elif not ids:
            status = "empty"
        elif ranks:
            status = "hit"
        elif unjudged:
            status = "unjudged"
        elif relevant:
            status = "no_evidence"
        else:
            status = "judged_negative"
        row = dict(query_id=key, status=status, unjudged=unjudged, returned=len(ids),
                   error=record.get("error"))
        if relevant:
            row["MRR@10"] = 1 / ranks[0] if ranks else 0
            for k in ks:
                count = sum(i <= k for i in ranks)
                row[f"Hit@{k}"] = int(count > 0)
                row[f"Recall@{k}"] = count / len(relevant)
                row[f"Precision@{k}"] = count / k
        details.append(row)
    positives = [r for r in details if "MRR@10" in r]
    negatives = [r for r in details if "MRR@10" not in r]
    keys = ["MRR@10"] + [f"{m}@{k}" for m in ("Hit", "Recall", "Precision") for k in ks]
    metrics = {k: sum(r[k] for r in positives)/len(positives) if positives else None for k in keys}
    metrics["search_failure_rate"] = 1 - metrics["Hit@10"] if positives else None
    for name, group in [("positive", positives), ("no_relevant", negatives)]:
        metrics[name] = dict(count=len(group), statuses=dict(Counter(r["status"] for r in group)),
                             with_unjudged=sum(bool(r["unjudged"]) for r in group),
                             with_results=sum(bool(r["returned"]) for r in group))
    return metrics, details


def latency(samples):
    durations = [s["ms"] for s in samples if not s["error"]]
    result = dict(attempts=len(samples), errors=len(samples)-len(durations))
    if durations:
        result.update(mean_ms=float(np.mean(durations)),
                      throughput_qps=1000 / float(np.mean(durations)))
        result.update({f"p{p}_ms": float(np.percentile(durations, p)) for p in (50, 95, 99)})
    return result
