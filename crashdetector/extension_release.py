"""Build the 1,000-clip release from audited CROWD and CAP media."""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import cap_extension
from . import routine_driving
from .crowd import rank
from .storage import configure, digest, local, read_json, write_json

DEST = "data/extension-1000"
PREVIOUS = "data/crowd/combined-manifest.json"
PARTITIONS = ("publisher", "threshold", "selection", "train")
TARGET = 1000


def take(rows, count):
    """Alternate labels, rotating through source groups within each label."""
    pools = defaultdict(list)
    for row in rows:
        pools[row["label"], row["recording_group"]].append(row)
    for items in pools.values():
        items.sort(key=lambda r:(r["label_basis"].startswith("publisher_model"), rank(r["path"])),
                   reverse=True)
    chosen = []
    groups, labels = Counter(), Counter()
    while pools and len(chosen) < count:
        key = min(pools, key=lambda k:(labels[k[0]], groups[k], rank(k[1])))
        chosen.append(pools[key].pop())
        groups[key] += 1
        labels[key[0]] += 1
        if not pools[key]:
            del pools[key]
    return chosen


def build():
    previous = read_json(PREVIOUS)
    crowd = read_json("data/crowd-02/added-clips.json")
    intervals = defaultdict(list)
    eligible = []
    for row in sorted(crowd, key=lambda r:(r["label_basis"].startswith("publisher_model"),rank(r["path"]))):
        windows = intervals[row["group"]]
        start, stop = row["source_start"], row["source_stop"]
        if any(min(stop, b)-max(start, a) > .1 for a,b in windows):
            continue
        windows.append((start,stop))
        eligible.append(row)
    cap = read_json(cap_extension.MANIFEST)
    routine = read_json(routine_driving.MANIFEST)
    audit = read_json(DEST + "/audit.json")
    if set(cap) | set(routine) != set(audit["excluded"]) | set(audit["kept"]):
        raise ValueError("Media candidates changed since their overlap audit")
    cap_reviews = read_json("data/mmau/reviews.json")
    routine_reviews = read_json("data/argoverse/reviews.json")
    for p in audit["kept"]:
        if p in routine:
            review = routine_reviews.get(p)
            if not review or review["label"] != "no_crash":
                continue
            if routine[p]["sha256"] != review["sha256"]:
                raise ValueError("Reviewed driving excerpt changed: " + p)
            eligible.append(dict(routine[p],label="no_crash",involvement=None,license="CC-BY-NC-SA-4.0",
                                 label_basis=review["method"],tags=["routine_driving"]))
            continue
        row = dict(cap[p],license="CC-BY-NC-4.0",
                   publisher_contact_seconds_in_encoded_clip=(cap[p]["source_contact_frame"]-1)/cap[p]["encoded_fps"])
        review = cap_reviews.get(p)
        if review:
            if row["sha256"] != review["sha256"]:
                raise ValueError("Reviewed CAP clip changed: " + p)
            if review["label"] == "ambiguous":
                continue
            row = dict(row, label=review["label"], involvement=review["involvement"],
                       label_basis=review["method"])
        eligible.append(row)
    if len(eligible) < TARGET:
        raise ValueError(f"{len(eligible)} eligible clips for {TARGET} requested")
    partitions = {s:[r for r in eligible if r["split"] == s] for s in PARTITIONS}
    selected = []
    for split, count in zip(PARTITIONS, (150, 70, 140, TARGET)):
        selected.extend(take(partitions[split], min(count, TARGET-len(selected))))
    if len(selected) < TARGET:
        already = {r["path"] for r in selected}
        selected.extend(take([r for r in eligible if r["path"] not in already], TARGET-len(selected)))
    selected.sort(key=lambda r:r["path"])
    if len(selected) != TARGET or len({r["sha256"] for r in selected}) != TARGET:
        raise ValueError("Expected 1,000 different files")
    old_hashes = {r["sha256"] for r in previous}
    for r in selected:
        if r["sha256"] in old_hashes or digest(local(r["path"])) != r["sha256"]:
            raise ValueError("Historical duplicate or changed file: "+r["path"])
        if r["split"] in ("threshold","publisher") and not r["label_basis"].startswith("single_model_visual"):
            raise ValueError("Missing held-out visual screen: "+r["path"])
    splits = {}
    for r in previous + selected:
        for field in ("recording_group", "sha256"):
            key = (field,r[field])
            if splits.setdefault(key,r["split"]) != r["split"]:
                raise ValueError("Conflicting partition for "+r[field])
    benchmark = [r for r in selected if r["split"] == "publisher"]
    if {r["label"] for r in benchmark} != {"crash","no_crash"}:
        raise ValueError("Benchmark needs both classes")
    model_dev = [r for r in read_json("data/expanded-manifest.json") if r["split"] != "publisher"]
    write_json(DEST+"/added-clips.json", selected)
    write_json(DEST+"/combined-manifest.json", previous + selected)
    write_json(DEST+"/benchmark-manifest.json", model_dev + benchmark)
    playlist = local(DEST + "/added-clips.m3u8")
    with NamedTemporaryFile("w", encoding="utf-8", dir=playlist.parent, delete=False) as stream:
        stream.write("#EXTM3U\n")
        for r in sorted(selected,key=lambda r:(r["split"],r["source"],r["path"])):
            media = local(r["path"])
            tag = r["involvement"] if r["involvement"] in {"own","third_party"} else r["label"]
            stream.write(f'#EXTINF:{r["duration"]:.3f},{r["split"]} / {tag} / {media.stem}\n')
            stream.write(media.relative_to(playlist.parent,walk_up=True).as_posix()+"\n")
    Path(stream.name).replace(playlist)
    inventory = dict(
        previous_examples=len(previous), added=len(selected), combined_examples=len(previous)+len(selected),
        prior_manifest_sha256=digest(local(PREVIOUS)), combined_manifest_sha256=digest(local(DEST+"/combined-manifest.json")),
        addition_sha256=digest(local(DEST+"/added-clips.json")), bytes=sum(local(r["path"]).stat().st_size for r in selected),
        eligible_before_selection=len(eligible), by_source=dict(Counter(r["source"] for r in selected)),
        by_label_basis=dict(Counter(r["label_basis"] for r in selected)),
        cap_screen_decisions=dict(Counter(v["label"] for v in cap_reviews.values())),
        argoverse_screen_decisions=dict(Counter(v["label"] for v in routine_reviews.values())),
        cap_argoverse_overlap_exclusions=dict(Counter(audit["excluded"].values())), partitions={})
    for split in PARTITIONS:
        rows = [r for r in selected if r["split"] == split]
        inventory["partitions"][split] = dict(
            clips=len(rows), labels=dict(Counter(r["label"] for r in rows)),
            crash_involvement=dict(Counter(r["involvement"] for r in rows if r["label"]=="crash")),
            near_misses=sum("near_miss" in r["tags"] for r in rows),
            recording_groups=len({r["recording_group"] for r in rows}))
    write_json("reports/extension-1000-inventory.json", inventory)
    print(inventory, flush=True)


if __name__ == "__main__":
    configure()
    build()
