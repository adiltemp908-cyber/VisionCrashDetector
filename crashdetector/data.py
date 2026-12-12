import csv
import json
import re
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .storage import ROOT, digest, local, read_json, write_json
from .video import decode, fingerprints

CCD = "https://github.com/Cogito2012/CarCrashDataset"


def ccd_rows():
    folder = local("data/ccd")
    label_file = folder / "Crash-1500.txt"
    if not label_file.is_file():
        return []
    rows = []
    for line in label_file.read_text().splitlines():
        match = re.fullmatch(r"(\d+),(\[[01, ]+\]),\d+,(\d+),([^,]+),([^,]+),(Yes|No)", line.strip())
        if not match:
            raise ValueError(f"Invalid CCD annotation: {line[:32]}")
        name, flags, recording, light, weather, ego = match.groups()
        path = folder / "Crash-1500" / f"{name}.mp4"
        if path.exists():
            active = np.flatnonzero(json.loads(flags))
            if not len(active):
                raise ValueError(f"Missing CCD accident frames: {name}")
            rows.append(dict(path=path.relative_to(ROOT).as_posix(), label="crash",
                             involvement="own" if ego == "Yes" else "third_party",
                             group="ccd-youtube-" + recording, source="CCD", terms=CCD,
                             impact=float(active[0])/10, end=float(active[-1]+1)/10,
                             tags=[light.lower(), weather.lower()], external=False))
    for path in sorted((folder / "Normal").glob("*.mp4")):
        rows.append(dict(path=path.relative_to(ROOT).as_posix(), label="no_crash",
                         involvement=None, group="ccd-bdd-" + path.stem, source="CCD/BDD100K",
                         terms=CCD, impact=None, end=None, tags=[], external=False))
    return rows


def reviewed_rows(path):
    rows = []
    with local(path).open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            label = item["label"].strip()
            role = item["involvement"].strip() or None
            if label not in {"crash", "no_crash", "ambiguous"} or (label == "crash" and role not in {"own", "third_party", "unknown"}) or (label != "crash" and role):
                raise ValueError(f"Invalid labels for {item['path']}")
            if not all(item[k].strip() for k in ("group", "source", "terms")):
                raise ValueError(f"Missing provenance for {item['path']}")
            if item["external"] not in {"0", "1"}:
                raise ValueError("external must be 0 or 1")
            external = item["external"] == "1" or item["source"].upper() == "DAD"
            final_vote = label + ("/" + role if role else "")
            if external:
                a, b = (item[k].strip() for k in ("reviewer_a", "reviewer_b"))
                votes = [item[k].strip() for k in ("vote_a", "vote_b")]
                allowed = {"no_crash", "ambiguous", "crash/own", "crash/third_party", "crash/unknown"}
                if not a or not b or a.casefold() == b.casefold() or not set(votes) <= allowed:
                    raise ValueError(f"Independent reviews required: {item['path']}")
                if votes[0] == votes[1] and final_vote != votes[0]:
                    raise ValueError("Consensus differs from final label")
                if votes[0] != votes[1] and not item.get("adjudication", "").strip():
                    raise ValueError("Disagreement requires an adjudication note")
            rows.append(dict(path=local(item["path"]).relative_to(ROOT).as_posix(),
                             start=float(item.get("start") or 0),
                             stop=float(item["stop"]) if item.get("stop") else None,
                             label=label, involvement=role, group=item["group"], source=item["source"],
                             terms=item["terms"], external=external, tags=item["tags"].split(),
                             impact=float(item["impact"]) if item["impact"] else None,
                             end=float(item["end"]) if item["end"] else None,
                             reviews={k:item.get(k, "") for k in ("reviewer_a", "vote_a", "reviewer_b", "vote_b", "adjudication")}))
    return rows


def group_rows(rows):
    parents = list(range(len(rows)))
    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    by_key = {}
    capacity = sum(len(row["fingerprints"]) for row in rows)
    hashes = np.empty(capacity,dtype=np.uint64)
    owners = np.empty(capacity,dtype=np.int32)
    count = 0
    for i, row in enumerate(rows):
        for key in (("recording", row["group"]), ("file", row["sha256"])):
            parents[root(i)] = root(by_key.setdefault(key, i))
        matches = defaultdict(lambda: (set(),set()))
        for value in row["fingerprints"]:
            near = np.flatnonzero(np.bitwise_count(hashes[:count] ^ np.uint64(value)) <= 6)
            for index in near:
                current,previous = matches[int(owners[index])]
                current.add(value)
                previous.add(int(hashes[index]))
        for j, (current,previous) in matches.items():
            if min(len(current),len(previous)) >= 3 and root(i)!=root(j):
                parents[root(i)] = root(j)
        end = count + len(row["fingerprints"])
        hashes[count:end] = row["fingerprints"]
        owners[count:end] = i
        count = end
    for i, row in enumerate(rows):
        row["recording_group"] = rows[root(i)]["group"]


def partition(rows, previously_seen=()):
    external = {r["recording_group"] for r in rows if r["external"]}
    dev = []
    for r in rows:
        if r["external"]:
            r["split"] = "external"
        elif r["recording_group"] in external:
            r["split"] = "overlap_excluded"
        elif r["label"] == "ambiguous":
            r["split"] = "ambiguous"
        else:
            dev.append(r)
    def holdout(items, fraction):
        if len({x["recording_group"] for x in items}) < 2:
            raise ValueError("Need more independent development recordings")
        labels = np.array([x["involvement"] or x["label"] for x in items])
        classes, counts = np.unique(labels, return_counts=True)
        target = counts * fraction
        best, cost = None, float("inf")
        for a, b in GroupShuffleSplit(128, test_size=fraction, random_state=42).split(
                labels, groups=[x["recording_group"] for x in items]):
            if any(len({items[i]["label"] for i in part}) < 2 for part in (a,b)):
                continue
            score = sum(abs((labels[b] == c).sum() - t) / max(t,1) for c,t in zip(classes,target))
            if score < cost:
                best, cost = (a,b), score
        if best is None:
            raise ValueError("Insufficient independent crash and no-crash groups for all splits")
        return [[items[i] for i in part] for part in best]
    # Reserve fresh recording groups for the full internal test after pilot development.
    protected = {r["recording_group"] for r in rows if r["path"] in previously_seen} if previously_seen else set()
    eligible = [r for r in dev if r["recording_group"] not in protected]
    for_development = [r for r in dev if r["recording_group"] in protected]
    rest, internal = holdout(eligible, 0.10*len(dev)/max(1,len(eligible)))
    rest.extend(for_development)
    rest, calib = holdout(rest, 0.15/0.90)
    train, select = holdout(rest, 0.15/0.75)
    for name, members in (("train",train), ("selection",select), ("threshold",calib), ("internal",internal)):
        for row in members:
            row["split"] = name


def prepare(extra=None, per_class=None, output="data/manifest.json"):
    rows = ccd_rows()
    ccd_paths = {r["path"] for r in rows}
    rows += [r for r in reviewed_rows("data/ccd-reviewed.csv") if r["path"] in ccd_paths]
    if extra:
        rows.extend(reviewed_rows(extra))
    if per_class:
        wanted = set()
        for folder,total in (("Crash-1500",1500),("Normal",3000)):
            for i in random.Random(42).sample(range(1,total+1),per_class):
                wanted.add(f"data/ccd/{folder}/{i:06d}.mp4")
        rows = [r for r in rows if r["path"] in wanted or r["path"] not in ccd_paths]
        missing = wanted.difference(r["path"] for r in rows)
        if missing:
            raise ValueError(f"Pilot still missing {len(missing)} clips. Finish fetch pilot --per-class {per_class}.")
    if not rows:
        raise ValueError("No videos found. Fetch CCD or pass --reviewed with a clip manifest.")
    seen = set()
    cache_path = local(".cache/fingerprints.json")
    cache = read_json(cache_path) if cache_path.exists() else {}
    for index,row in enumerate(rows):
        path = local(row["path"])
        key = path,row.get("start",0),row.get("stop")
        if key in seen:
            raise ValueError(f"Duplicate manifest path: {path}")
        seen.add(key)
        sha = digest(path)
        if sha not in cache:
            clip = decode(path, size=64)
            cache[sha] = dict(duration=clip.duration, fingerprints=fingerprints(clip))
            if (index+1)%250 == 0:
                write_json(cache_path,cache)
                print(f"Fingerprinted {index+1} of {len(rows)} clips",flush=True)
        row.update(cache[sha], sha256=sha)
        if row.get("stop") is not None or row.get("start"):
            start = row.get("start",0)
            stop = row.get("stop") or row["duration"]
            if not 0 <= start < stop <= row["duration"]+1e-6:
                raise ValueError(f"Invalid excerpt bounds: {path}")
            row["duration"] = stop-start
        impact, end = row["impact"], row["end"]
        if impact is not None:
            if row["label"] != "crash" or not 0 <= impact < row["duration"] + 1e-5:
                raise ValueError(f"Invalid impact time: {path}")
            row["tags"].append("impact_" + ("beginning" if impact < row["duration"]/3 else
                                           "middle" if impact < 2*row["duration"]/3 else "end"))
        if end is not None and (impact is None or not impact <= end <= row["duration"]+0.11):
            raise ValueError(f"Invalid impact interval: {path}")
    write_json(cache_path, cache)
    group_rows(rows)
    pilot_path = local("data/pilot-manifest.json")
    previous = {r["path"] for r in read_json(pilot_path)} if not per_class and len(ccd_paths)==4500 and pilot_path.exists() else set()
    partition(rows, previous)
    for row in rows:
        del row["fingerprints"]
    write_json(output, rows)
    return rows
