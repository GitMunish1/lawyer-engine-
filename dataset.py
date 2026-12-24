"""Build P3 research samples, keeping unreviewed records out of approved exports."""
import argparse
from pathlib import Path
import hashlib
import json
import re
import subprocess
from urllib.parse import urlparse

from mentor import ROOT, ROLES, prepare, training_rows, unique, write_private

DATA = ROOT / "p3/matters.json"
SPLITS = ("train", "validation", "test")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def load(path=DATA):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def audit_pdf(source, folder):
    path = folder / Path(source["url"]).name
    if digest(path.read_bytes()) != source["sha256"]:
        raise ValueError("PDF checksum mismatch")
    text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"]).decode()
    if source["anchor"].casefold() not in " ".join(text.split()).casefold():
        raise ValueError("Passage marker not found")


def build(records, pdf_dir=None, approvals=None):
    seen = set()
    parts = {s: [] for s in SPLITS}
    index = []
    for record in records:
        case, src, split = record["case"], record["source"], record["split"]
        key = record["id"]
        if split not in parts or record["review"] != "unreviewed":
            raise ValueError("Invalid split or embedded sign-off")
        if not re.fullmatch(r'SC24-[0-9]{2}', key):
            raise ValueError("Bad record ID")
        url = urlparse(src["url"])
        if url.scheme != "https" or url.netloc != "api.sci.gov.in" or not url.path.endswith(".pdf"):
            raise ValueError("Unexpected court source")
        if not re.fullmatch('[0-9a-f]{64}', src["sha256"]) or not src["anchor"].strip():
            raise ValueError("Bad source metadata")
        packet = prepare(case)
        if packet["flags"] or set(packet["extracts"]) != {"E1","E2","A1"}:
            raise ValueError("Missing evidence or authority")
        law = packet["extracts"]["A1"]
        if (src["date"] != case["as_of"] or law["valid_from"] != src["date"]
                or not all(s and s in law["location"] for s in (src["title"],src["pin"]))):
            raise ValueError("Authority mismatch")
        for label, value in [('id', key), ('url', url.path), ('pdf', src["sha256"]),
                             ('title', src['title']), ('question', case['question']),
                             ('evidence', packet['extracts']['E1']['text']),
                             ('evidence', packet['extracts']['E2']['text'])]:
            token = (label, ' '.join(value.casefold().split()))
            if token in seen:
                raise ValueError("Duplicate " + label)
            seen.add(token)
        if pdf_dir:
            audit_pdf(src, pdf_dir)
        rows = training_rows(case, record["answers"])
        fingerprint = digest(json.dumps(record, sort_keys=True, ensure_ascii=False).encode())
        include = approvals is None
        if approvals is not None and key in approvals:
            approval = approvals[key]
            if (approval.get('sha256') != fingerprint or not str(approval.get('reviewer') or '').strip()
                    or approval.get('approved') is not True):
                raise ValueError("Stale or incomplete approval")
            include = True
        index.append(dict(id=key, split=split, sha256=fingerprint, included=include,
                          source=src['url'], roles=list(ROLES)))
        if include:
            parts[split].extend(rows)
    if approvals is not None and set(approvals) - {r['id'] for r in index}:
        raise ValueError("Unknown approval ID")
    if not records:
        raise ValueError("Empty corpus")
    return parts, index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pdf-dir", type=Path)
    p.add_argument("--input", type=Path, default=DATA)
    p.add_argument("--approvals", type=Path)
    args = p.parse_args()
    parts, index = build(load(args.input), args.pdf_dir,
                         load(args.approvals) if args.approvals else None)
    mode = "approved" if args.approvals else "research"
    if mode == 'approved' and not parts['train']:
        p.error("No approved training matters")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = dict(mode=mode, pdf_checks=bool(args.pdf_dir), records=index, files={})
    for name, rows in parts.items():
        if not rows:
            continue
        path = args.output / f"{mode}-{name}.jsonl"
        write_private(path, '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows))
        manifest["files"][path.name] = dict(rows=len(rows), sha256=digest(path.read_bytes()))
    write_private(args.output / 'manifest.json', json.dumps(manifest, indent=2))
    print(mode, {k:len(v) for k,v in parts.items()})


if __name__ == "__main__":
    main()
