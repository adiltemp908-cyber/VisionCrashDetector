"""Add a source-grouped batch of vehicle conflicts from the CROWD Crash release."""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import av

from .cycleclips import public_mp4, recordings, write_excerpt
from .storage import configure, digest, local, read_json, write_json

REV = "59213d3b79a8f86bd465324c622840de0ce1209c"
SOURCE = "https://github.com/crowd-dataset/car-crash-yt/tree/"+REV
PLAN = "data/crowd/batch.json"
INDEX_HASH = "39f7c34576e45ba4ff21b5793ab0505e79507928f763ed907e72d852c06a6637"
# Both uploads contain simulated driving, including one titled BeamNG.drive.
SIMULATED_UPLOADS = {"l6guE7SUZ7M", "5tAAFfNws1g"}
NONCONTACT = re.compile(r"\b(?:nearly|almost|narrowly|prevent(?:s|ed|ing)?)\b", re.I)
CONTACT = re.compile(r"\b(collides? with|colliding with|crashes? into|crashing into|rear[- ]ends?|rear[- ]ended by|strikes|slams into|smashes into|sideswipes|hits)\b",re.I)
AVOID = re.compile(r"\b(avoid(?:s|ed|ing)?|near[- ]miss|narrowly miss(?:es|ed)?|close call|no contact|without (?:any )?(?:contact|colliding))\b",re.I)


def rank(value):
    return hashlib.sha256(("vehicle-conflicts-v1:"+value).encode()).hexdigest()


def label(row):
    if row["camera_view"]!="dashcam" or not row["channel"].strip():
        return
    if not 4<=float(row["duration_seconds"] or 0)<=22 or float(row["confidence"] or 0)<.95:
        return
    text=row["short_description"]
    if not re.search(r"\b(car|sedan|suv|truck|van|vehicle|motorcycle|bus|pickup)\b",text,re.I):
        return
    if row["event_kind"]=="collision" and row["first_harmful_event"]=="motor_vehicle_in_transport":
        if CONTACT.search(text) and not AVOID.search(text):
            return "crash"
    if row["event_kind"]=="near_collision" and AVOID.search(text) and not CONTACT.search(text):
        if not re.search(r"\b(?:possible impact|or (?:a |an )?(?:impact|collision)|aftermath|already crashed)\b",text,re.I):
            return "no_crash"


def source_index():
    index=local("data/crowd/crash_segments.csv")
    if not index.exists():
        index.parent.mkdir(parents=True, exist_ok=True)
        url=f"https://raw.githubusercontent.com/crowd-dataset/car-crash-yt/{REV}/crash_segments.csv"
        with NamedTemporaryFile(dir=index.parent, delete=False) as tmp:
            download=Path(tmp.name)
        try:
            with urlopen(url,timeout=90) as response, download.open("wb") as out:
                copyfileobj(response,out)
            if digest(download)!=INDEX_HASH:
                raise ValueError("Downloaded CROWD Crash index failed its SHA-256 check")
            download.replace(index)
        finally:
            download.unlink(missing_ok=True)
    if digest(index)!=INDEX_HASH:
        raise ValueError("Local CROWD Crash index differs from the pinned release")
    return index


def plan():
    index=source_index()
    known=set(recordings())
    eligible=defaultdict(lambda:defaultdict(list))
    with index.open(encoding="utf-8-sig",newline="") as stream:
        for r in csv.DictReader(stream):
            key=r["video_id"]
            if key in known or not re.fullmatch(r"[\w-]{11}",key):
                continue
            kind=label(r)
            if kind and re.fullmatch(re.escape(key)+r"_\d+",r["segment_id"]):
                start,stop=float(r["start_time"]),float(r["end_time"])
                if 0<=start<stop and 4<=stop-start<=22:
                    eligible[key][kind].append(r)
    def priority(key):
        counts=[len(eligible[key][k]) for k in ("crash","no_crash")]
        return -min(min(counts),6),-sum(min(n,8) for n in counts),rank(key)
    channels=Counter()
    rows=[]
    for key in sorted(eligible,key=priority):
        selected=[]
        for kind,items in eligible[key].items():
            for r in sorted(items,key=lambda x:rank(x["segment_id"]))[:8]:
                selected.append(dict(id=r["segment_id"],upload=key,channel=r["channel"].strip().casefold(),
                                     label=kind,start=float(r["start_time"]),stop=float(r["end_time"]),
                                     description=r["short_description"],time_of_day=r["time_of_day"],weather=r["weather"]))
        channel=selected[0]["channel"]
        if channels[channel]>=6: continue
        channels[channel]+=1
        rows.extend(selected)
        if sum(channels.values())>=200: break
    write_json(PLAN,dict(revision=REV,index_sha256=digest(index),rows=rows))
    print("Selected",len(rows),"clips,",len(channels),"channels",Counter(r["label"] for r in rows))


def path_for(r, folder="data/crowd"):
    return folder+"/clips/"+r["id"]+".mp4"


def fetch(folder="data/crowd", batch="batch", unavailable="unavailable"):
    by_upload=defaultdict(list)
    for r in read_json(folder+"/"+batch+".json")["rows"]:
        if not local(path_for(r,folder)).exists(): by_upload[r["upload"]].append(r)
    def one(pair):
        key,rows=pair
        failures={}
        try:
            with public_mp4(key) as remote,av.open(remote,format="mp4") as source:
                for r in sorted(rows,key=lambda r:r["start"]):
                    try:
                        write_excerpt(source,local(path_for(r,folder)),r["start"],r["stop"])
                    except (av.FFmpegError,ValueError,OSError) as exc:
                        failures[r["id"]]=type(exc).__name__
        except Exception as exc:
            failures.update({r["id"]:type(exc).__name__ for r in rows if not local(path_for(r,folder)).exists()})
        return failures
    failures={}
    with ThreadPoolExecutor(6) as pool:
        for i,failed in enumerate(pool.map(one,by_upload.items()),1):
            failures.update(failed)
            if i%10==0: print("Processed",i,"of",len(by_upload),"uploads",flush=True)
    write_json(folder+"/"+unavailable+".json",failures)
    print("New files",sum(map(len,by_upload.values()))-len(failures),flush=True)


def source_split(channel):
    # Reserve these regional collections together with the hashed publisher groups.
    if channel in {"dash cam owners australia", "dashcam asia"}:
        return "publisher"
    slot=int(rank(channel)[:8],16)%100
    if slot<18: return "publisher"
    if slot<28: return "threshold"
    if slot<40: return "selection"
    return "train"


def available(folder="data/crowd", batch="batch"):
    return {path_for(r,folder):r for r in read_json(folder+"/"+batch+".json")["rows"] if local(path_for(r,folder)).is_file()}


def prepare_audit():
    from .expansion import inventory
    from .overlap import audit
    rows=available()
    new=inventory(sorted(map(local,rows)),".cache/crowd-media.json")
    base=read_json("data/manifest.json")
    fingerprints=read_json(".cache/fingerprints.json")
    old={r["path"]:dict(fingerprints[r["sha256"]],sha256=r["sha256"]) for r in base}
    old.update(read_json(".cache/expansion-media.json"))
    edges=audit(old,new,".cache/crowd-landmarks.json")
    group_audit(rows, old, new, edges)


def group_audit(rows, old, new, edges, folder="data/crowd"):
    from .data import group_rows
    def split(row):
        return row["split"] if "split" in row else source_split(row["channel"])
    parent={}
    def root(p):
        while p in parent:
            p=parent[p]
        return p
    for a,b in edges:
        x,y=root(a),root(b)
        if x!=y: parent[x]=y
    comparison=[dict(path=p,group=root(p),sha256=m["sha256"],fingerprints=m["fingerprints"])
                for p,m in (old|new).items()]
    group_rows(comparison)
    clusters=defaultdict(list)
    for r in comparison: clusters[r["recording_group"]].append(r["path"])
    banned={}
    for paths in clusters.values():
        fresh=[rows[p] for p in paths if p in rows]
        if not fresh: continue
        reason=None
        if any(p in old for p in paths): reason="upload_has_historical_overlap"
        elif len({split(r) for r in fresh})>1: reason="upload_has_cross_split_overlap"
        if reason:
            for r in fresh: banned[r["upload"]]=reason
    kept=[];excluded={}
    for paths in clusters.values():
        candidates=[]
        for p in paths:
            if p not in rows: continue
            reason=banned.get(rows[p]["upload"])
            if reason: excluded[p]=reason
            else: candidates.append(p)
        if not candidates: continue
        if len({rows[p]["label"] for p in candidates})>1:
            excluded.update(dict.fromkeys(candidates,"inconsistent_duplicate_labels"))
            continue
        winner,*copies=sorted(candidates,key=rank)
        kept.append(winner)
        excluded.update(dict.fromkeys(copies,"duplicate_scene"))
    write_json(folder+"/audit.json",dict(kept=sorted(kept),excluded=excluded,overlapping_uploads=banned,
               previous_files=len(old),decoded=len(new),landmark_pairs=len(edges)))
    print("Post-audit",Counter((split(rows[p]),rows[p]["label"]) for p in kept),flush=True)


def prepare(folder="data/crowd", metadata=None, previous="data/expanded-manifest.json",
            screened_splits=("publisher",), reject_description=None):
    metadata=available(folder) if metadata is None else metadata
    name=Path(folder).name
    media=read_json(f".cache/{name}-media.json")
    audit=read_json(folder+"/audit.json")
    if set(metadata) != set(audit["kept"]) | set(audit["excluded"]):
        raise ValueError("The available clips changed. Run the CROWD overlap audit again.")
    reviews_path=local(folder+"/reviews.json")
    reviews=read_json(reviews_path) if reviews_path.exists() else {}
    old=read_json(previous)
    added=[]; excluded={}
    for p in audit["kept"]:
        r=metadata[p]; m=media[p]; split=source_split(r["channel"])
        if digest(local(p))!=m["sha256"]:
            raise ValueError("Audited footage changed: "+p)
        review=reviews.get(p)
        if review and review["sha256"]!=m["sha256"]:
            raise ValueError("Reviewed footage changed: "+p)
        if r["upload"] in SIMULATED_UPLOADS:
            excluded[p]="simulated_upload"
            continue
        if reject_description and reject_description.search(r["description"]+" "+r.get("impact_description","")):
            excluded[p]="simulation_or_racetrack"
            continue
        if not review and r["label"]=="crash" and NONCONTACT.search(r["description"]):
            excluded[p]="possible_noncontact_description"
            continue
        if (review and review["label"]=="ambiguous") or (split in screened_splits and not review):
            excluded[p]="ambiguous" if review else "reserved_for_review"
            continue
        kind=review["label"] if review else r["label"]
        role=review.get("involvement","unknown") if review else "unknown"
        tags=["vehicle_conflict",r["time_of_day"],r["weather"]]
        if kind=="no_crash" and (review.get("near_miss") if review else r["label"]=="no_crash"):
            tags.append("near_miss")
        added.append(dict(path=p,sha256=m["sha256"],duration=m["duration"],label=kind,
                          involvement=role if kind=="crash" else None,impact=None,end=None,
                          recording_group="crowd-channel-"+r["channel"],group="crowd-upload-"+r["upload"],
                          source="CROWD Crash",terms=SOURCE,split=split,external=split=="publisher",
                          source_url="https://www.youtube.com/watch?v="+r["upload"],source_start=r["start"],
                          source_stop=r["stop"],description=r["description"],publisher_label=r["label"],
                          label_basis=review["method"] if review else "publisher_model_description_and_event_kind",tags=tags))
        if "impact_description" in r:
            added[-1]["publisher_impact_description"]=r["impact_description"]
    benchmark=[r for r in added if r["split"]=="publisher"]
    split_keys={}
    for r in old+added:
        for k in (r["recording_group"],r["sha256"]):
            if split_keys.setdefault(k,r["split"])!=r["split"]: raise ValueError("Cross-split overlap: "+k)
    write_json(folder+"/added-clips.json",added)
    write_json(folder+"/combined-manifest.json",old+added)
    # The previous detector checks its original development signature at evaluation.
    model_base=read_json("data/expanded-manifest.json")
    write_json(folder+"/benchmark-manifest.json",[r for r in model_base if r["split"]!="publisher"]+benchmark)
    write_json(f"reports/{name}-inventory.json",dict(source=SOURCE,prior_manifest_sha256=digest(local(previous)),
               downloaded=audit["decoded"],selected=len(added),overlap_exclusions=dict(Counter(audit["excluded"].values())),
               review_exclusions=dict(Counter(excluded.values())),channels=len({r["recording_group"] for r in added}),
               uploads=len({r["group"] for r in added}),reviewed_examples=sum(r["path"] in reviews for r in added),
               additions={s:dict(Counter(r["label"] for r in added if r["split"]==s))
                          for s in ("train","selection","threshold","publisher")}))


if __name__=="__main__":
    configure()
    parser=argparse.ArgumentParser(description=__doc__)
    actions={"plan":plan,"fetch":fetch,"audit":prepare_audit,"prepare":prepare}
    parser.add_argument("action",choices=actions)
    args=parser.parse_args()
    actions[args.action]()
