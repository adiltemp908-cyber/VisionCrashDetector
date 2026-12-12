"""Audit additional native CAP crash sequences and previously unused JAAD videos."""
from pathlib import Path

from . import cap_extension, crowd, crowd_next
from .expansion import JAAD, inventory
from .release7500 import FOLDER, baseline
from .storage import configure, local, read_json, write_json


def native_cap(parts):
    previous = read_json(cap_extension.MANIFEST)
    dest = FOLDER+"/cap-native.json"
    if not local(dest).exists():
        write_json(dest,previous)
    original = cap_extension.MANIFEST
    try:
        cap_extension.MANIFEST = dest
        cap_extension.extract(parts)
    finally:
        cap_extension.MANIFEST = original


def candidates(family):
    if family == "cap":
        old = read_json(cap_extension.MANIFEST)
        return {p:dict(r,upload=r["group"]) for p,r in read_json(FOLDER+"/cap-native.json").items() if p not in old}
    used = {r["path"] for r in baseline()}
    old = read_json("reports/expansion-inventory.json")["excluded_full_clips"]
    return {p:dict(upload="jaad-"+Path(p).stem,split="publisher",label="unscreened") for p,status in old.items()
            if p.startswith("data/jaad/") and p not in used and status=="no_accepted_full_clip_label"}


def audit(family):
    from .overlap import audit as match
    rows = candidates(family)
    cache = ".cache/release-7500-"+family
    old = (crowd_next.historical() | read_json(".cache/crowd-02-media.json") |
           read_json(".cache/cap-av2-media.json") | read_json(".cache/release-7500-media.json"))
    for p in rows:
        old.pop(p,None)
    media = inventory(sorted(map(local,rows)),cache+"-media.json")
    edges = match(old,media,cache+"-landmarks.json")
    crowd.group_audit(rows,old,media,edges,FOLDER+"/"+family)


def collect(family,reviews):
    path = FOLDER+"/"+family+"/audit.json"
    rows = candidates(family)
    audit_log = read_json(path)
    if set(rows) != set(audit_log["kept"]) | set(audit_log["excluded"]):
        raise ValueError("Native candidate set differs from its audit")
    media = read_json(".cache/release-7500-"+family+"-media.json")
    result = []
    for p in audit_log["kept"]:
        r, m = rows[p], media[p]
        review = reviews.get(p)
        if review and m["sha256"] != review["sha256"]:
            raise ValueError("Native clip review differs from file: "+p)
        if family == "jaad":
            if not review or review["label"] != "no_crash":
                continue
            tags = ["pedestrian_interaction"]
            if review["near_miss"]:
                tags.append("near_miss")
            result.append(dict(path=p,sha256=m["sha256"],duration=m["duration"],group=r["upload"],
                               source="JAAD",terms=JAAD,source_url=JAAD,source_sequence=Path(p).stem,
                               recording_group="JAAD-collection",split="publisher",external=True,
                               label="no_crash",impact=None,end=None,involvement=None,label_basis=review["method"],tags=tags))
        else:
            if r["sha256"]!=m["sha256"] or abs(r["duration"]-m["duration"])>.005:
                raise ValueError("Native sequence did not match publisher frame count: "+p)
            record = dict(r,license="CC-BY-NC-4.0",
                          publisher_contact_seconds_in_encoded_clip=(r["source_contact_frame"]-1)/r["encoded_fps"])
            record.pop("upload")
            result.append(record)
    return result


if __name__ == "__main__":
    import argparse
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("extract","audit-jaad","audit-cap"))
    parser.add_argument("--parts",type=int,default=10)
    args = parser.parse_args()
    if args.action=="extract":
        native_cap(args.parts)
    else:
        audit(args.action.split("-")[1])
