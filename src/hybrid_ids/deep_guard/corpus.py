import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from html import unescape

import numpy as np
import yaml

from .files import CONFIG, DATA, config, digest, download, read, save


def clean(text):
    text = re.sub(r"\(Citation: [^)]*\)|</?code>", "", text)
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    return " ".join(unescape(text).split())


def active(obj):
    return not (obj.get("revoked") or obj.get("x_mitre_deprecated"))


def attack(path, version):
    objects = read(path)["objects"]
    collection, = [o for o in objects if o["type"] == "x-mitre-collection"]
    if (collection["name"], collection["spec_version"], collection["x_mitre_version"]) != (
        "Enterprise ATT&CK", "2.1", version
    ):
        raise ValueError("Unexpected STIX collection")
    by_id = {o["id"]: o for o in objects if active(o)}
    links = defaultdict(list)
    for rel in by_id.values():
        if rel["type"] == "relationship" and rel["relationship_type"] in {"detects", "mitigates"}:
            if rel["source_ref"] in by_id:
                links[rel["target_ref"]].append((by_id[rel["source_ref"]], rel))

    for item in objects:
        if item["type"] != "attack-pattern":
            continue
        ref = next(r for r in item["external_references"] if r["source_name"] == "mitre-attack")
        detection, mitigation = [], []
        for obj, rel in links[item["id"]]:
            if obj["type"] == "x-mitre-detection-strategy":
                detection.extend([obj["name"], obj.get("description", "")])
                for key in obj.get("x_mitre_analytic_refs", []):
                    if key in by_id:
                        detection.append(by_id[key].get("description", ""))
            elif obj["type"] == "course-of-action":
                mitigation.extend([obj["name"], rel.get("description") or obj.get("description", "")])
        yield (ref["external_id"], item["name"], ref["url"], active(item),
               [item.get("description", "")], detection, mitigation)


def capec(path, version):
    root = ET.parse(path).getroot()
    if root.get("Version") != version or root.get("Name") != "CAPEC":
        raise ValueError("Unexpected CAPEC catalog")
    for item in root.findall("{*}Attack_Patterns/{*}Attack_Pattern"):
        number = item.attrib["ID"]

        def fields(*names):
            return [" ".join(e.itertext()) for name in names for e in item.findall("{*}" + name)]

        yield (f"CAPEC-{number}", item.attrib["Name"],
               f"https://capec.mitre.org/data/definitions/{number}.html",
               item.get("Status") in {"Draft", "Stable", "Usable"},
               fields("Description", "Extended_Description"), fields("Indicators"), fields("Mitigations"))


def validate(docs):
    if not docs:
        raise ValueError("Empty corpus")
    ids, texts = set(), set()
    for d in docs:
        for key in ("doc_id", "source", "source_id", "source_url", "title", "text"):
            if not isinstance(d.get(key), str) or not d[key].strip():
                raise ValueError(f"Missing {key}")
        source, sid = d["source"], d["source_id"]
        if source == "attack" and re.fullmatch(r"T\d{4}(?:\.\d{3})?", sid):
            url = "https://attack.mitre.org/techniques/" + sid.replace(".", "/")
        elif source == "capec" and re.fullmatch(r"CAPEC-\d+", sid):
            url = f"https://capec.mitre.org/data/definitions/{sid[6:]}.html"
        else:
            raise ValueError(sid)
        if d["doc_id"] != f"{source}:{sid}" or d["source_url"].rstrip("/") != url:
            raise ValueError(f"Invalid provenance: {sid}")
        if d["doc_id"] in ids or d["text"] in texts:
            raise ValueError(f"Duplicate: {sid}")
        ids.add(d["doc_id"])
        texts.add(d["text"])
    return ids


def distribution(lengths):
    return dict(zip(["min", "p50", "p95", "max"],
                    np.percentile(lengths, [0, 50, 95, 100]).tolist()))


def build(fetch=False):
    cfg = config()
    selection = CONFIG / "selection.yaml"
    families = yaml.safe_load(selection.read_text(encoding="utf8"))
    approved = [f"CAPEC-{s}" if isinstance(s, int) else s for group in families.values() for s in group]
    selected = set(approved)
    if len(approved) != len(selected):
        raise ValueError("Duplicate selection")
    docs, sources = [], {}
    for name, extractor in (("attack", attack), ("capec", capec)):
        spec = cfg["sources"][name]
        path = DATA / "raw" / spec["url"].split("/")[-1]
        if fetch:
            download(spec["url"], path, spec["sha256"])
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Changed source: {path}")
        counts = Counter()
        for sid, title, url, valid, desc, detection, mitigation in extractor(path, spec["version"]):
            counts["total"] += 1
            if not valid:
                counts["inactive"] += 1
            elif not clean(" ".join(desc)):
                counts["missing_description"] += 1
            elif sid not in selected:
                counts["outside_selection"] += 1
            else:
                counts["included"] += 1
                counts["detection"] += bool(clean(" ".join(detection)))
                counts["mitigation"] += bool(clean(" ".join(mitigation)))
                lines = dict.fromkeys(filter(None, map(clean, [title, *desc, *detection, *mitigation])))
                docs.append(dict(doc_id=f"{name}:{sid}", source=name, source_id=sid,
                                 source_url=url, title=title, text="\n".join(lines)))
        counts["excluded"] = counts["total"] - counts["included"]
        ratios = {k + "_ratio": counts[k] / counts["included"] for k in ("detection", "mitigation")}
        sources[name] = dict(spec, counts=dict(counts), **ratios,
                             notice_sha256=digest(DATA / spec["notice"]))
    docs.sort(key=lambda d: d["doc_id"])
    validate(docs)
    missing = selected.difference(d["source_id"] for d in docs)
    if missing:
        raise ValueError(f"Invalid selections: {missing}")
    corpus = DATA / "corpus.jsonl"
    save(corpus, docs)
    save(DATA / "included_ids.json", {s: [d["source_id"] for d in docs if d["source"] == s]
                                      for s in sources})
    manifest = dict(version=cfg["corpus_version"], sources=sources, documents=len(docs),
                    collection_date=cfg["collection_date"], collection_timezone="Asia/Seoul",
                    selection_sha256=digest(selection), sha256=digest(corpus),
                    words=distribution([len(d["text"].split()) for d in docs]))
    save(DATA / "manifest.json", manifest)
    return manifest
