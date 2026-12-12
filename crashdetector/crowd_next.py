"""Acquire new CROWD Crash uploads from channels absent from the first batch."""
import argparse
import csv
import re
from collections import Counter, defaultdict

from . import crowd
from .storage import configure, local, read_json, write_json


FOLDER = "data/crowd-02"
NONCONTACT = re.compile(r"\b(?:no (?:visible |physical |actual |direct |clear )*(?:contact|impact|collision)|without (?:any |actual |physical |visible |making )*(?:contact|impact|colliding)|does not (?:make contact|collide)|avoid(?:ed|s|ing)? (?:a |the )?collision)\b", re.I)
SIMULATION = re.compile(r"beamng|grand theft auto|\bgta\b|simulat|gameplay|crash test|recreation|animation", re.I)


def plan(supplement=False):
    previous = read_json(crowd.PLAN)["rows"]
    if supplement:
        previous += read_json(FOLDER+"/batch.json")["rows"] + read_json(FOLDER+"/impact-batch.json")["rows"]
    used_uploads = {r["upload"] for r in previous} | set(crowd.recordings())
    used_channels = set() if supplement else {r["channel"] for r in previous}
    candidates = defaultdict(lambda: defaultdict(list))
    with crowd.source_index().open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            channel = r["channel"].strip().casefold()
            key = r["video_id"]
            if channel in used_channels or channel in {"wreck check","ruin motion"} or key in used_uploads or not re.fullmatch(r"[\w-]{11}",key):
                continue
            if SIMULATION.search(r["title"]+" "+r["short_description"]) or not re.fullmatch(re.escape(key)+r"_\d+",r["segment_id"]):
                continue
            label = crowd.label(r)
            impact = r["impact_description"]
            if label == "crash":
                if (crowd.NONCONTACT.search(r["short_description"]+" "+impact)
                        or NONCONTACT.search(impact) or not crowd.CONTACT.search(impact)):
                    continue
            elif label != "no_crash" or not NONCONTACT.search(impact):
                continue
            start, stop = float(r["start_time"]), float(r["end_time"])
            if 0 <= start < stop and 4 <= stop-start <= 22:
                candidates[key][label].append(dict(id=r["segment_id"],upload=key,channel=channel,
                    label=label,start=start,stop=stop,description=r["short_description"],
                    impact_description=impact,time_of_day=r["time_of_day"],weather=r["weather"]))

    def priority(key):
        counts = [len(candidates[key][label]) for label in ("crash","no_crash")]
        return -min(min(counts),4), -sum(min(n,6) for n in counts), crowd.rank(key)

    channels = Counter()
    rows = []
    for key in sorted(candidates,key=priority):
        batch = [r for group in candidates[key].values()
                 for r in sorted(group,key=lambda item:crowd.rank(item["id"]))[:6]]
        channel = batch[0]["channel"]
        if channels[channel] >= (22 if supplement else 3):
            continue
        channels[channel] += 1
        rows.extend(batch)
        if (len(rows)>=2800 if supplement else sum(channels.values())==150):
            break
    batch_name = "supplement" if supplement else "batch"
    write_json(f"{FOLDER}/{batch_name}.json",dict(revision=crowd.REV,index_sha256=crowd.INDEX_HASH,rows=rows))
    print(len(rows),"candidates",len(channels),"channels",Counter(r["label"] for r in rows))
    if supplement:
        return
    # Add impact-rich sources that the balanced upload selection passed over.
    selected = {r["upload"] for r in rows}
    impacts = []
    impact_channels = Counter()
    for key in sorted(candidates.keys()-selected,
                      key=lambda k:(-min(8,len(candidates[k]["crash"])),crowd.rank(k))):
        clips = sorted(candidates[key]["crash"], key=lambda r:crowd.rank(r["id"]))
        if not clips or impact_channels[clips[0]["channel"]] >= 3:
            continue
        impact_channels[clips[0]["channel"]] += 1
        impacts.extend(clips[:8])
        if sum(impact_channels.values()) == 100:
            break
    write_json(FOLDER+"/impact-batch.json",dict(revision=crowd.REV,index_sha256=crowd.INDEX_HASH,rows=impacts))
    print(len(impacts),"additional impact candidates")


def available():
    rows = crowd.available(FOLDER) | crowd.available(FOLDER,"impact-batch")
    for batch in ("supplement","collisions"):
        if local(f"{FOLDER}/{batch}.json").exists():
            rows.update(crowd.available(FOLDER,batch))
    return rows


def collisions():
    """Sample new uploads, including longer excerpts and fixed-object crashes."""
    used = set(crowd.recordings())
    for path in (crowd.PLAN,FOLDER+"/batch.json",FOLDER+"/impact-batch.json",FOLDER+"/supplement.json"):
        used.update(r["upload"] for r in read_json(path)["rows"])
    groups = defaultdict(list)
    with crowd.source_index().open(encoding="utf-8-sig",newline="") as stream:
        for r in csv.DictReader(stream):
            key, channel = r["video_id"], r["channel"].strip().casefold()
            if key in used or not channel or channel in {"wreck check","ruin motion"}:
                continue
            if not re.fullmatch(r"[\w-]{11}",key) or not re.fullmatch(re.escape(key)+r"_\d+",r["segment_id"]):
                continue
            if r["camera_view"]!="dashcam" or r["event_kind"]!="collision" or float(r["confidence"] or 0)<.95:
                continue
            short, impact = r["short_description"],r["impact_description"]
            description = short+" "+impact
            if SIMULATION.search(r["title"]+" "+description) or crowd.NONCONTACT.search(description) or NONCONTACT.search(description) or crowd.AVOID.search(description):
                continue
            if not crowd.CONTACT.search(short) or not crowd.CONTACT.search(impact):
                continue
            if r["first_harmful_event"] not in {"motor_vehicle_in_transport","parked_motor_vehicle","other_traffic_barrier","tree_standing_only","wall","other_post_pole_or_other_supports"}:
                continue
            start,stop = float(r["start_time"]),float(r["end_time"])
            if not 4 <= stop-start <= 80:
                continue
            if stop-start>24:
                if not r["impact_time_in_video"]:
                    continue
                contact = float(r["impact_time_in_video"])
                if not start+.4 <= contact <= stop-.4:
                    continue
                start, stop = max(start,contact-8), min(stop,contact+5)
            groups[key].append(dict(id=r["segment_id"],upload=key,channel=channel,label="crash",
                start=start,stop=stop,description=short,
                impact_description=impact,time_of_day=r["time_of_day"],weather=r["weather"]))
    rows = []
    channels = Counter()
    for key in sorted(groups,key=lambda k:(-min(5,len(groups[k])),crowd.rank(k))):
        candidates = groups[key]
        channel = candidates[0]["channel"]
        if channels[channel]>=10:
            continue
        rows.extend(sorted(candidates,key=lambda r:crowd.rank(r["id"]))[:5])
        channels[channel]+=1
        if len(rows)>=650:
            break
    write_json(FOLDER+"/collisions.json",dict(revision=crowd.REV,index_sha256=crowd.INDEX_HASH,rows=rows))
    print(len(rows),"collision candidates",len(channels),"channels")


def prepare():
    crowd.prepare(FOLDER, available(), "data/crowd/combined-manifest.json",
                  screened_splits=("publisher","threshold"),
                  reject_description=re.compile(r"\b(?:video game|gameplay|beamng|racetrack|race track|(?:ai|computer)[ -]generated)\b",re.I))


def historical():
    base = read_json("data/manifest.json")
    fingerprints = read_json(".cache/fingerprints.json")
    old = {r["path"]: dict(fingerprints[r["sha256"]],sha256=r["sha256"]) for r in base}
    old.update(read_json(".cache/expansion-media.json"))
    old.update(read_json(".cache/crowd-media.json"))
    return old


def audit():
    from .expansion import inventory
    from .overlap import audit as match
    rows = available()
    new = inventory(sorted(map(local, rows)), ".cache/crowd-02-media.json")
    old = historical()
    edges = match(old,new,".cache/crowd-02-landmarks.json")
    crowd.group_audit(rows,old,new,edges,FOLDER)


if __name__ == "__main__":
    configure()
    actions = {"plan": plan, "fetch": lambda: crowd.fetch(FOLDER),
               "plan-supplement": lambda: plan(True),
               "plan-collisions": collisions,
               "fetch-collisions": lambda: crowd.fetch(FOLDER,"collisions","unavailable-collisions"),
               "fetch-supplement": lambda: crowd.fetch(FOLDER,"supplement","unavailable-supplement"),
               "fetch-impacts": lambda: crowd.fetch(FOLDER,"impact-batch","unavailable-impacts"),
               "audit": audit, "prepare": prepare}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=actions)
    actions[parser.parse_args().action]()
