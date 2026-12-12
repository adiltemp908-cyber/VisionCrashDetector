"""Extend the frozen 7,169-example manifest with new road-conflict excerpts."""
import argparse
import csv
import re
from collections import Counter, defaultdict

from . import crowd, crowd_next
from .storage import configure, digest, local, read_json, write_json

FOLDER = "data/release-7500"
BASE = "data/extension-1000/combined-manifest.json"
BASE_SHA = "33c8170655549798a0bdd56e1591903c1a33e6eb0df7570e6e439d30939fdd89"


def baseline():
    if digest(local(BASE)) != BASE_SHA:
        raise ValueError("The previous release has changed")
    return read_json(BASE)


def unique_baseline():
    original = baseline()
    repeats = Counter(r["path"] for r in original)
    rows = [r for r in original if repeats[r["path"]] == 1 or r.get("stop") is None]
    if len({r["sha256"] for r in rows}) != len(rows) or len(rows)!=7118:
        raise ValueError("Unexpected historical file count")
    return rows


def plan():
    base = baseline()
    batches = [crowd.PLAN] + ["data/crowd-02/"+n+".json" for n in
                              ("batch", "impact-batch", "supplement", "collisions")]
    intervals = defaultdict(list)
    used = set()
    for f in batches:
        for r in read_json(f)["rows"]:
            intervals[r["upload"]].append((r["start"], r["stop"]))
            used.add(r["id"])
    active = {r["source_url"].split("v=")[-1] for r in base if r["source"]=="CROWD Crash"}
    known = set(crowd.recordings()) | crowd.SIMULATED_UPLOADS
    for path in ("data/crowd/audit.json","data/crowd-02/audit.json"):
        known.update(read_json(path)["overlapping_uploads"])
    groups = defaultdict(list)
    with crowd.source_index().open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            key, ident = r["video_id"], r["segment_id"]
            if key in known or ident in used or not re.fullmatch(r"[\w-]{11}", key) or not re.fullmatch(re.escape(key)+r"_\d+",ident):
                continue
            label = crowd.label(r)
            if not label:
                continue
            channel = r["channel"].strip().casefold()
            desc, impact = r["short_description"], r["impact_description"]
            text = desc+" "+impact
            if channel in {"wreck check","ruin motion"} or crowd_next.SIMULATION.search(r["title"]+" "+text):
                continue
            if re.search(r"video game|race ?track|(?:ai|computer)[ -]generated",text,re.I):
                continue
            if label=="crash" and (not crowd.CONTACT.search(impact) or crowd.NONCONTACT.search(text) or crowd_next.NONCONTACT.search(text)):
                continue
            start, stop = float(r["start_time"]),float(r["end_time"])
            if not 0 <= start < stop or not 4 <= stop-start <= 22:
                continue
            if any(min(stop,b)>max(start,a) for a,b in intervals[key]):
                continue
            groups[key].append(dict(id=ident,upload=key,channel=channel,label=label,start=start,stop=stop,
                                    description=desc,impact_description=impact,time_of_day=r["time_of_day"],weather=r["weather"]))
    planned = []
    for key in sorted(groups,key=lambda k:(k not in active,-min(len(groups[k]),12),crowd.rank(k))):
        items = sorted(groups[key],key=lambda r:(r["label"]=="no_crash" and not crowd_next.NONCONTACT.search(r["impact_description"]),crowd.rank(r["id"])))
        taken = 0
        for r in items:
            a,b = r["start"],r["stop"]
            if any(min(b,y)>max(a,x) for x,y in intervals[key]):
                continue
            intervals[key].append((a,b))
            planned.append(r)
            taken += 1
            if taken == 14:
                break
        if len(planned)>=1250:
            break
    write_json(FOLDER+"/batch.json",dict(revision=crowd.REV,index_sha256=crowd.INDEX_HASH,rows=planned))
    print("Planned",len(planned),Counter(r["label"] for r in planned),len({r["upload"] for r in planned}),"uploads")


def plan_impacts():
    active = {r["source_url"].split("v=")[-1] for r in baseline() if r["source"]=="CROWD Crash"}
    blocked = set(crowd.recordings()) | crowd.SIMULATED_UPLOADS
    for path in ("data/crowd/audit.json","data/crowd-02/audit.json"):
        blocked.update(read_json(path)["overlapping_uploads"])
    windows = defaultdict(list)
    for f in [crowd.PLAN,FOLDER+"/batch.json"] + ["data/crowd-02/"+n+".json" for n in
                              ("batch", "impact-batch", "supplement", "collisions")]:
        for r in read_json(f)["rows"]:
            windows[r["upload"]].append((r["start"],r["stop"]))
    groups = defaultdict(list)
    with crowd.source_index().open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            key = r["video_id"]
            if key not in active or key in blocked or r["camera_view"]!="dashcam" or r["event_kind"]!="collision":
                continue
            if not re.fullmatch(re.escape(key)+r"_\d+",r["segment_id"]) or not r["impact_time_in_video"] or float(r["confidence"] or 0)<.95:
                continue
            short,impact = r["short_description"],r["impact_description"]
            text = short+" "+impact
            if (not crowd.CONTACT.search(short) or not crowd.CONTACT.search(impact)
                    or crowd_next.NONCONTACT.search(text) or crowd.NONCONTACT.search(text) or crowd.AVOID.search(text)
                    or crowd_next.SIMULATION.search(r["title"]+" "+text)
                    or re.search(r"video game|race ?track|(?:ai|computer)[ -]generated",text,re.I)):
                continue
            contact = float(r["impact_time_in_video"])
            a,b = float(r["start_time"]),float(r["end_time"])
            if not a+.5 <= contact <= b-.5 or any(min(b,y)>max(a,x) for x,y in windows[key]):
                continue
            start,stop = max(a,contact-5),min(b,contact+3)
            if stop-start<3.5:
                continue
            channel = r["channel"].strip().casefold()
            if channel in {"wreck check","ruin motion"}:
                continue
            groups[key].append(dict(id=r["segment_id"],upload=key,channel=channel,label="crash",start=start,stop=stop,
                              description=short,impact_description=impact,time_of_day=r["time_of_day"],weather=r["weather"]))
    ranked = []
    for key,items in groups.items():
        for i,r in enumerate(sorted(items,key=lambda x:crowd.rank(x["id"]))[:8]):
            ranked.append((i,crowd.rank(key),r))
    selected=[]
    for _,__,r in sorted(ranked,key=lambda x:x[:2]):
        a,b,key=r["start"],r["stop"],r["upload"]
        if any(min(b,y)>max(a,x) for x,y in windows[key]):
            continue
        windows[key].append((a,b))
        selected.append(r)
        if len(selected)==320:
            break
    write_json(FOLDER+"/impacts.json",dict(revision=crowd.REV,index_sha256=crowd.INDEX_HASH,rows=selected))
    print("Extra collision candidates",len(selected))


def available():
    return crowd.available(FOLDER) | crowd.available(FOLDER,"cycle") | crowd.available(FOLDER,"impacts")


def audit():
    from .expansion import inventory
    from .overlap import audit as match
    rows = available()
    old = crowd_next.historical() | read_json(".cache/crowd-02-media.json") | read_json(".cache/cap-av2-media.json")
    new = inventory(sorted(map(local,rows)),".cache/release-7500-media.json")
    edges = match(old,new,".cache/release-7500-landmarks.json")
    crowd.group_audit(rows,old,new,edges,FOLDER)


def plan_cycle():
    from .cycleclips import recordings, clip_path, seconds
    from .expansion import CYCLE
    base = baseline()
    prior = read_json("reports/expansion-inventory.json")
    banned = set(prior["historical_overlap_uploads"]) | set(prior["cross_split_uploads"])
    splits = read_json("data/expansion-upload-splits.json")
    existing = defaultdict(list)
    for r in base:
        if r["source"]=="CycleCrash":
            splits[r["group"]] = r["split"]
            existing[r["group"]].append((r["source_start"], r["source_stop"]))
    items = []
    for upload,segments in sorted(recordings().items()):
        group = "cycle-"+upload
        if group in banned:
            continue
        counts = Counter()
        for r in sorted(segments,key=lambda r:crowd.rank(r["Id"])):
            if clip_path(r).exists():
                continue
            start,stop = seconds(r["Start Time"]),seconds(r["End Time"])
            if not 2.5<=stop-start<=22 or any(min(stop,b)>max(start,a) for a,b in existing[group]):
                continue
            severity, impact, role = r["Severity Score"], None, None
            if severity in {"1","2","3","4"} and r["Object Involved"] in {"Car","Car-Door","Truck","Bus","Motorcycle"} and r["Time of Collision"]!="N.A.":
                impact = seconds(r["Time of Collision"])-start
                if not 0 <= impact < stop-start-.12:
                    continue
                label,basis = "crash","publisher_severity"
                role = {"0":"third_party","1":"own"}.get(r["Ego Accident"],"unknown")
            elif severity=="N.A." and r["Object Involved"]=="N.A." and r["Time of Collision"]=="N.A.":
                label,basis = "no_crash","publisher_accident_free"
            else:
                continue
            if counts[label]>=30:
                continue
            counts[label]+=1
            existing[group].append((start,stop))
            items.append(dict(id="cycle-"+r["Id"],upload=upload,group=group,source="CycleCrash",terms=CYCLE,
                              start=start,stop=stop,label=label,label_basis=basis,involvement=role,impact=impact,
                              severity=severity,split=splits.get(group,crowd.source_split(group))))
    write_json(FOLDER+"/cycle.json",dict(rows=items))
    print("CycleCrash candidates",Counter(r["label"] for r in items),flush=True)


def annotated(path, row, media, review):
    native = row.get("source") == "CycleCrash"
    split = row["split"] if native else crowd.source_split(row["channel"])
    if review and review["sha256"] != media["sha256"]:
        raise ValueError("Review no longer matches media: "+path)
    if review and review["label"] == "ambiguous":
        return
    if not review and split in {"publisher", "threshold"}:
        return
    if not native and not review:
        description = row["description"]+" "+row["impact_description"]
        if re.search(r"\b(?:static image|title card|screen recording|video game|race ?track|website|montage|aftermath)\b",description,re.I):
            return
        if row["label"] == "no_crash" and not crowd_next.NONCONTACT.search(row["impact_description"]):
            return
        if row["label"] == "crash" and not crowd.CONTACT.search(row["description"]):
            return
    label = review["label"] if review else row["label"]
    role = review["involvement"] if review else row.get("involvement", "unknown")
    impact = row.get("impact") if label == row["label"] == "crash" else None
    if impact is not None and not 0 <= impact < media["duration"]:
        return
    # Discard partial downloads even if the container still decodes.
    if abs(row["stop"]-row["start"]-media["duration"]) > .55:
        return
    if native:
        group = recording = row["group"]
        tags = ["cyclist"]
        provenance = dict(source=row["source"], terms=row["terms"], publisher_severity=row["severity"])
        basis = row["label_basis"]
    else:
        group = "crowd-upload-"+row["upload"]
        recording = "crowd-channel-"+row["channel"]
        tags = ["vehicle_conflict", row["weather"], row["time_of_day"]]
        provenance = dict(source="CROWD Crash", terms=crowd.SOURCE, description=row["description"],
                          publisher_impact_description=row["impact_description"])
        basis = "publisher_model_description_and_event_kind"
    near_miss = review["near_miss"] if review else False
    if not native and not review and label == "no_crash":
        text = row["impact_description"]
        near_miss = bool(re.search(r"\b(?:nearly|narrowly|almost|close call|(?:brakes?|braking|swerves?) to avoid)\b",text,re.I))
    if label == "no_crash" and near_miss:
        tags.append("near_miss")
    return dict(path=path, sha256=media["sha256"], duration=media["duration"], label=label,
                involvement=role if label=="crash" else None, impact=impact, end=None,
                split=split, external=split=="publisher", group=group, recording_group=recording,
                source_url="https://www.youtube.com/watch?v="+row["upload"], source_start=row["start"],
                source_stop=row["stop"], publisher_label=row["label"], tags=tags,
                label_basis=review["method"] if review else basis, **provenance)


def build():
    from .extension_release import take
    from .release7500_extra import collect
    previous = unique_baseline()
    audit_log = read_json(FOLDER+"/audit.json")
    rows = available()
    if set(rows) != set(audit_log["kept"]) | set(audit_log["excluded"]):
        raise ValueError("Run audit on the current candidate files")
    media = read_json(".cache/release-7500-media.json")
    reviews = read_json(FOLDER+"/reviews.json")
    eligible = []
    for p in audit_log["kept"]:
        record = annotated(p, rows[p], media[p], reviews.get(p))
        if record:
            eligible.append(record)
    for family in ("jaad", "cap"):
        eligible.extend(collect(family,reviews))
    target = 7500-len(previous)
    selected = []
    for split,quota in (("publisher",40),("threshold",20),("selection",35),("train",target)):
        pool = [r for r in eligible if r["split"] == split]
        selected.extend(take(pool,min(quota,target-len(selected))))
    included = {r["path"] for r in selected}
    selected.extend(take([r for r in eligible if r["path"] not in included],target-len(selected)))
    selected.sort(key=lambda r:r["path"])
    if len(selected) != target:
        raise ValueError(f"Only {len(selected)} eligible clips for {target} additions")
    windows = defaultdict(list)
    hashes = {r["sha256"] for r in previous}
    paths = {r["path"] for r in previous}
    for r in previous:
        if r.get("source_start") is not None:
            windows[r["source_url"]].append((r["source_start"],r["source_stop"]))
    for r in selected:
        if r["path"] in paths or r["sha256"] in hashes or digest(local(r["path"])) != r["sha256"]:
            raise ValueError("Duplicate or changed file: "+r["path"])
        if r.get("source_start") is not None:
            spans = windows[r["source_url"]]
            if any(min(r["source_stop"],b)>max(r["source_start"],a) for a,b in spans):
                raise ValueError("Overlapping excerpt: "+r["path"])
            spans.append((r["source_start"],r["source_stop"]))
        hashes.add(r["sha256"])
        paths.add(r["path"])
    combined = previous+selected
    splits = {}
    for r in combined:
        for field in ("recording_group","sha256"):
            if splits.setdefault((field,r[field]),r["split"]) != r["split"]:
                raise ValueError("Split conflict: "+r["path"])
    benchmark = [r for r in selected if r["split"]=="publisher"]
    original_dev = [r for r in read_json("data/expanded-manifest.json") if r["split"]!="publisher"]
    write_json(FOLDER+"/added-clips.json",selected)
    write_json(FOLDER+"/combined-manifest.json",combined)
    write_json(FOLDER+"/benchmark-manifest.json",original_dev+benchmark)
    playlist = local(FOLDER+"/added-clips.m3u8")
    lines = ["#EXTM3U"]
    for row in sorted(selected,key=lambda r:(r["split"],r["label"],r["path"])):
        name = local(row["path"]).relative_to(playlist.parent,walk_up=True).as_posix()
        lines.extend((f'#EXTINF:{row["duration"]:.3f},{row["split"]} / {row["label"]} / {name}',name))
    from tempfile import NamedTemporaryFile
    from pathlib import Path
    with NamedTemporaryFile("w",encoding="utf-8",dir=playlist.parent,delete=False) as tmp:
        tmp.write("\n".join(lines)+"\n")
    Path(tmp.name).replace(playlist)
    def breakdown(items):
        return {key:dict(Counter(r["label"] for r in items if r["split"]==key))
                for key in sorted({r["split"] for r in items})}
    inventory = dict(previous=len(previous), previous_labeled_windows=len(baseline()),
                     auxiliary_preimpact_windows=len(baseline())-len(previous), added=len(selected), total=len(combined),
                     prior_manifest_sha256=BASE_SHA, combined_manifest_sha256=digest(local(FOLDER+"/combined-manifest.json")),
                     added_splits=breakdown(selected), combined_splits=breakdown(combined),
                     sources=dict(Counter(r["source"] for r in selected)),
                     label_basis=dict(Counter(r["label_basis"] for r in selected)),
                     added_near_misses=sum("near_miss" in r["tags"] for r in selected),
                     added_crash_roles=dict(Counter(r["involvement"] for r in selected if r["label"]=="crash")),
                     candidates=audit_log["decoded"]+sum(read_json(FOLDER+"/"+s+"/audit.json")["decoded"]
                                                          for s in ("jaad","cap")), eligible=len(eligible),
                     historical_files_checked=audit_log["previous_files"])
    write_json("reports/release-7500-inventory.json",inventory)
    print(inventory)


def verify():
    import av
    from concurrent.futures import ThreadPoolExecutor
    from .model import development_signature
    previous = unique_baseline()
    added = read_json(FOLDER+"/added-clips.json")
    full = read_json(FOLDER+"/combined-manifest.json")
    held = read_json(FOLDER+"/benchmark-manifest.json")
    if full != previous+added or len(full)!=7500 or len({r["sha256"] for r in full})!=7500:
        raise ValueError("Combined release count, membership or file uniqueness changed")
    if len({r["path"] for r in full})!=7500:
        raise ValueError("Duplicate path in release")
    playlist = local(FOLDER+"/added-clips.m3u8")
    entries = [line for line in playlist.read_text(encoding="utf8").splitlines() if line and not line.startswith("#")]
    if (len(entries)!=len(added) or {local(playlist.parent/name) for name in entries} != {local(r["path"]) for r in added}):
        raise ValueError("Playlist differs from added files")
    if development_signature(held)!=development_signature(read_json("data/expanded-manifest.json")):
        raise ValueError("Original model development signature changed")
    if [r for r in held if r["split"]=="publisher"]!=[r for r in added if r["split"]=="publisher"]:
        raise ValueError("Benchmark membership changed")
    def check_hash(row):
        if digest(local(row["path"]))!=row["sha256"]:
            raise ValueError("File failed SHA-256 check: "+row["path"])
    def decode_all(row):
        with av.open(str(local(row["path"]))) as container:
            stream = container.streams.video[0]
            count = 0
            for frame in container.decode(stream):
                if count == 0:
                    start = float(frame.time)
                count += 1
            if not count or count!=stream.frames:
                raise ValueError("Incomplete decode: "+row["path"])
            if row.get("source_frame_count",count)!=count:
                raise ValueError("Publisher frame count mismatch: "+row["path"])
            duration = float(frame.time+frame.duration*frame.time_base)-start
            if abs(row["duration"]-duration)>.005:
                raise ValueError("Clip duration changed: "+row["path"])
            return count
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check_hash, full))
        frames = sum(pool.map(decode_all, added))
    report = dict(files_verified=len(full), newly_decoded=len(added), decoded_frames=frames,
                  combined_manifest_sha256=digest(local(FOLDER+"/combined-manifest.json")))
    write_json("reports/release-7500-verification.json",report)
    print(report)


if __name__ == "__main__":
    configure()
    actions = {"plan":plan,"fetch":lambda:crowd.fetch(FOLDER),"audit":audit,"build":build,"verify":verify,
               "plan-impacts":plan_impacts,"fetch-impacts":lambda:crowd.fetch(FOLDER,"impacts","impacts-unavailable"),
               "plan-cycle":plan_cycle,"fetch-cycle":lambda:crowd.fetch(FOLDER,"cycle","cycle-unavailable")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=actions)
    actions[parser.parse_args().action]()
