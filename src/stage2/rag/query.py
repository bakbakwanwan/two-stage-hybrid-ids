import csv
import re
from collections import defaultdict

from .files import rows


def queries(path):
    result, scenarios = {}, {}
    for q in rows(path):
        key, group = q["query_id"], q["scenario_id"]
        if not key or key in result or not group or not q["text"].strip() or not q["attack_family"]:
            raise ValueError(f"Invalid query {key}")
        if q["query_type"] not in {"concept", "behavior", "alert", "no_relevant"}:
            raise ValueError(key)
        if q["has_relevant_document"] is not (q["query_type"] != "no_relevant"):
            raise ValueError(f"Check relevance flag {key}")
        if q["split"] not in {"validation", "test"} or scenarios.setdefault(group, q["split"]) != q["split"]:
            raise ValueError(f"Split leakage {group}")
        if re.search(r"\b(?:CAPEC-\d+|T\d{4})\b", q["text"], re.I):
            raise ValueError(f"ID leakage {key}")
        result[key] = q
    if not result:
        raise ValueError("Missing queries")
    return result


def qrels(path, qs, ids):
    judged = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames or reader.fieldnames[:3] != ["query_id", "doc_id", "relevance"]:
            raise ValueError("Invalid qrels header")
        for row in reader:
            key, doc, label = row["query_id"], row["doc_id"], row["relevance"]
            if key not in qs or doc not in ids or label not in {"0", "1"} or doc in judged[key]:
                raise ValueError(f"Invalid judgment {row}")
            judged[key][doc] = int(label)
    for key, q in qs.items():
        if not judged[key] or any(judged[key].values()) != q["has_relevant_document"]:
            raise ValueError(f"Missing or inconsistent judgments for {key}")
    return dict(judged)
