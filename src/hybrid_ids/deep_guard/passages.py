"""Measure full documents first. Preserve all text, splitting at whitespace if necessary."""
from tokenizers import Tokenizer

from .corpus import distribution, validate
from .files import CACHE, DATA, config, digest, read, rows, save


def split_text(text, fits):
    if fits(text):
        yield text
        return
    boundaries = [i+1 for i, ch in enumerate(text) if ch.isspace() and i+1 < len(text)]
    if not boundaries:
        raise ValueError("Unbreakable span exceeds model limit")
    cut = min(boundaries, key=lambda i: abs(i - len(text)/2))
    yield from split_text(text[:cut], fits)
    yield from split_text(text[cut:], fits)


def prepare():
    docs = rows(DATA / "corpus.jsonl")
    validate(docs)
    manifest = read(DATA / "manifest.json")
    if digest(DATA / "corpus.jsonl") != manifest["sha256"]:
        raise ValueError("Rebuild corpus first")
    models = {t["model"]: t for t in config()["tokenizers"]}
    tokenizers = {}
    stats = {}
    for key, spec in models.items():
        tok = Tokenizer.from_file(str(CACHE / spec["revision"] / "tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()
        tokenizers[key] = tok
        lengths = [len(tok.encode(d["text"]).ids) for d in docs]
        over = sum(x > spec["limit"] for x in lengths)
        stats[key] = dict(tokens=distribution(lengths), over_limit=over, ratio=over/len(docs),
                          revision=spec["revision"], limit=spec["limit"])

    def fits(text):
        return all(len(t.encode(text).ids) <= models[k]["limit"] for k, t in tokenizers.items())

    parts = [dict(doc_id=d["doc_id"], part=i, text=text)
             for d in docs for i, text in enumerate(split_text(d["text"], fits))]
    for k, tok in tokenizers.items():
        stats[k]["max_passage_tokens"] = max(len(tok.encode(p["text"]).ids) for p in parts)
    target = DATA / "passages.jsonl"
    save(target, parts)
    return dict(corpus_sha256=manifest["sha256"], sha256=digest(target), passages=len(parts),
                models=stats, method="recursive whitespace halves, max score per parent")
