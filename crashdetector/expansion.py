"""Prepare additional real dashcam footage without reassigning historical recordings."""
import argparse
import hashlib
import re
import shutil
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .cycleclips import clip_path, recordings, seconds
from .storage import ROOT, configure, digest, local, read_json, write_json
from .video import decode, fingerprints

VRU = "https://huggingface.co/datasets/VRUAccidentAnonymous/VRU-Accident"
JAAD = "https://github.com/ykotseruba/JAAD"
CYCLE = "https://github.com/DeSinister/CycleCrash"
VRU_SHA = "469dbcef0d3aec281092f21106f2204848fd6e1ac29f5abe6c65671b478593e3"


def media_files():
    paths = []
    for folder, archive, pattern, count in (
        ("vru","VRU_videos.zip",r"VRU_videos/(CAP_DATA|DADA_2000|DoTA|MANUAL_DATA)/VRU_\d+\.mp4",1000),
        ("jaad","JAAD_clips.zip",r"JAAD_clips/video_\d{4}\.mp4",346),
    ):
        src = local(f"data/{folder}/{archive}")
        if folder == "vru" and digest(src) != VRU_SHA:
            raise ValueError("VRU archive checksum differs from the published LFS digest")
        with zipfile.ZipFile(src) as z:
            members = [m for m in z.infolist() if re.fullmatch(pattern,m.filename)]
            if len({m.filename for m in members}) != count or len(members) != count:
                raise ValueError(f"Unexpected {folder} release inventory")
            for member in members:
                path = local(src.parent / member.filename)
                path.parent.mkdir(parents=True,exist_ok=True)
                if (not path.exists() or path.stat().st_size != member.file_size
                        or zlib.crc32(path.read_bytes()) != member.CRC):
                    tmp = path.with_suffix(".partial")
                    with z.open(member) as f, tmp.open("wb") as out:
                        shutil.copyfileobj(f,out)
                    tmp.replace(path)
                paths.append(path)
    paths.extend(sorted(local("data/cyclecrash/clips").glob("[0-9][0-9][0-9][0-9].mp4")))
    return paths


def inventory(paths=None, cache_file=".cache/expansion-media.json"):
    if paths is None:
        paths = media_files()
    cache_file = local(cache_file)
    cache = read_json(cache_file) if cache_file.exists() else {}
    def inspect(path):
        key = path.relative_to(ROOT).as_posix()
        sha = digest(path)
        if key in cache and cache[key]["sha256"] == sha:
            return key, cache[key]
        clip = decode(path, size=64)
        return key, dict(sha256=sha, duration=clip.duration, fingerprints=fingerprints(clip))
    result = {}
    with ThreadPoolExecutor(4) as pool:
        for i,(key,item) in enumerate(pool.map(inspect,paths),1):
            result[key] = item
            if i % 100 == 0:
                write_json(cache_file,cache | result)
                print("Decoded",i,"/",len(paths),flush=True)
    write_json(cache_file,result)
    return result


def vru_labels():
    result = {}
    for labels in sorted(local("data/vru").glob("*_VQA_annotation.json")):
        family = labels.name.split("_VQA_")[0]
        captions = read_json(labels.with_name(family+"_Dense_Caption.json"))
        for name, question in read_json(labels).items():
            path = "data/vru/"+name.removeprefix("./")
            caption = captions[name.removesuffix(".mp4")]["gt"]
            item = question["accident type"]
            answers = dict(re.findall(r"(?:^|,\s*)([A-D])\.\s*(.*?)(?=,\s*[A-D]\.|$)",item["options"]))
            answer = answers.get(item["GT"], "").lower().strip()
            definite = (re.search(r"\b(hits|crashes into)\b",answer) and " or nearmiss" not in answer
                        and not re.search(r"near[- ]?(?:miss|collision|crash)|narrowly (?:miss|avoid)|without (?:any |physical )?contact"
                                          r"|no (?:physical |visible )?(?:contact|impact|collision)|avoid(?:s|ed) (?:a |the )?collision",
                                          caption,re.I))
            result[path] = dict(source="VRU-Accident/"+family, terms=VRU, label="crash" if definite else "ambiguous",
                                involvement="own" if definite and answer.startswith(("ego-car","ego-vehicle")) else "unknown",
                                impact=None, group="vru-"+family+"-"+Path(path).stem, tags=["vulnerable_road_user",family],
                                label_basis="publisher_accident_type", publisher_answer=answer,
                                caption_key=hashlib.sha256(" ".join(caption.lower().split()).encode()).hexdigest())
    return result


def cycle_labels(media, screens):
    result = {}
    vehicles = {"Car","Car-Door","Truck","Bus","Motorcycle"}
    for upload, items in recordings().items():
        for item in items:
            path = clip_path(item).relative_to(ROOT).as_posix()
            if path not in media:
                continue
            severity = item["Severity Score"]
            label, role, impact = "ambiguous", None, None
            tags, basis = ["cyclist"], "publisher_severity"
            if severity == "N.A." and item["Time of Collision"] == "N.A." and item["Object Involved"] == "N.A.":
                label, basis = "no_crash", "publisher_accident_free"
            elif severity == "0" and path in screens:
                label, basis = "no_crash", screens[path]["method"]
                if screens[path].get("near_miss"):
                    tags.append("near_miss")
            elif severity in {"1","2","3","4"} and item["Object Involved"] in vehicles and item["Time of Collision"]!="N.A.":
                t = seconds(item["Time of Collision"])-seconds(item["Start Time"])
                if 0 <= t < media[path]["duration"]-.09:
                    label,impact = "crash",t
                    role = {"1":"own","0":"third_party"}.get(item["Ego Accident"],"unknown")
            result[path] = dict(source="CycleCrash",terms=CYCLE,group="cycle-"+upload,impact=impact,
                                label=label,involvement=role,tags=tags,label_basis=basis,
                                source_url="https://www.youtube.com/watch?v="+upload,source_start=seconds(item["Start Time"]),
                                source_stop=seconds(item["End Time"]),publisher_severity=severity)
    return result


def build(media):
    from .data import group_rows
    historical = read_json("data/manifest.json")
    old_cache = read_json(".cache/fingerprints.json")
    screens = {r["path"]:r for r in read_json("data/expansion-screen.json")
               if r["screen"]=="clear_no_crash" and r["sha256"]==media.get(r["path"],{}).get("sha256")}
    labels = vru_labels() | cycle_labels(media,screens)
    for review in read_json("data/expansion-event-review.json"):
        path=review["path"]
        if media[path]["sha256"]!=review["sha256"]:
            raise ValueError("Reviewed VRU clip changed: "+path)
        labels[path].update(label=review["label"],involvement=None,impact=None,label_basis=review["method"])
        if review["near_miss"]:
            labels[path]["tags"].append("near_miss")
    for path in media:
        if path.startswith("data/jaad/"):
            labels[path] = dict(source="JAAD",terms=JAAD,group="jaad-"+Path(path).stem,
                                label="unlabeled",involvement=None,impact=None,tags=["pedestrian_interaction"])
    if set(labels) != set(media):
        raise ValueError("Video inventory and release annotations differ")
    old = {r["path"]:r for r in historical}
    comparison = [dict(path=p,group=p,sha256=r["sha256"],fingerprints=old_cache[r["sha256"]]["fingerprints"])
                  for p,r in old.items()]
    comparison.extend(dict(path=p,group=labels[p].get("caption_key",p),sha256=v["sha256"],fingerprints=v["fingerprints"])
                      for p,v in media.items())
    # Merge scene matches even when an editor changed the crop or the two
    # excerpts show different moments of the same recording.
    aliases = {r["path"]:r["group"] for r in comparison}
    parent = {}
    def root(key):
        while key in parent:
            key=parent[key]
        return key
    edges = read_json(".cache/expansion-landmark-matches.json") + read_json("data/expansion-overlap-review.json")
    for a,b in edges:
        if a not in aliases or b not in aliases:
            continue
        left,right = root(aliases[a]),root(aliases[b])
        if left != right:
            parent[left]=right
    for r in comparison:
        r["group"]=root(r["group"])
    group_rows(comparison)
    clusters = defaultdict(list)
    for r in comparison:
        clusters[r["recording_group"]].append(r["path"])
    # An overlap with a historical recording disqualifies that entire CycleCrash upload.
    banned = {labels[p]["group"] for paths in clusters.values() if any(p in old for p in paths)
              for p in paths if p in labels and labels[p]["source"]=="CycleCrash"}
    assignment = read_json("data/expansion-upload-splits.json")
    def assigned(row):
        source=row["source"]
        if source=="CycleCrash":
            bucket=int(hashlib.sha256(row["group"].encode()).hexdigest()[:8],16)%10
            fallback=("publisher","publisher","selection","threshold")[bucket] if bucket<4 else "train"
            return assignment.get(row["group"],fallback)
        if source in {"VRU-Accident/MANUAL_DATA","JAAD"}: return "publisher"
        return "selection" if source=="VRU-Accident/DoTA" else "train"
    cross_split_uploads=set()
    for paths in clusters.values():
        members=[labels[p] for p in paths if p in labels]
        if len({assigned(r) for r in members})>1:
            cross_split_uploads.update(r["group"] for r in members if r["source"]=="CycleCrash")
    excluded = {}
    retained = []
    def prefer(path):
        row = labels[path]
        eligible = row["label"] in {"crash","no_crash"} or path in screens
        return (not eligible, row["source"] not in {"VRU-Accident/MANUAL_DATA","JAAD"},
                path not in screens,path)
    for paths in clusters.values():
        new = [p for p in paths if p in media]
        if not new:
            continue
        if any(p in old for p in paths):
            excluded.update(dict.fromkeys(new,"historical_content_overlap"))
            continue
        priority={"train":0,"selection":1,"threshold":2,"publisher":3}
        protected=max(priority[assigned(labels[p])] for p in new)
        available = []
        for p in new:
            if labels[p]["group"] in banned:
                excluded[p] = "upload_overlaps_historical_recording"
            elif labels[p]["group"] in cross_split_uploads:
                excluded[p] = "upload_overlaps_another_split"
            elif priority[assigned(labels[p])]<protected:
                excluded[p] = "content_reserved_for_other_split"
            else:
                available.append(p)
        if available:
            different = {labels[p]["label"] for p in available} & {"crash","no_crash"}
            if len(different)>1:
                excluded.update(dict.fromkeys(available,"conflicting_content_labels"))
                continue
            first,*duplicates = sorted(available,key=prefer)
            retained.append(first)
            excluded.update(dict.fromkeys(duplicates,"duplicate_or_visually_similar"))

    added = []
    for path in sorted(retained):
        r = labels[path].copy()
        r.pop("caption_key",None)
        source,label = r["source"],r["label"]
        split=assigned(r)
        duration = media[path]["duration"]
        group = (source+"-collection" if source.startswith("VRU-Accident/") or source=="JAAD"
                 else r["group"])
        r.update(path=path,sha256=media[path]["sha256"],duration=duration,end=None,
                 recording_group=group,
                 split=split,external=split=="publisher")
        if label in {"crash","no_crash"}:
            if not split:
                raise ValueError("No split for usable clip")
            added.append(r)
        else:
            excluded[path] = "no_accepted_full_clip_label"
        if path in screens and source!="CycleCrash" and label!="no_crash":
            s = screens[path]
            if not 0<=s["start"]<s["stop"]<=duration+.001:
                raise ValueError("Invalid screened interval: "+path)
            added.append(dict(r,label="no_crash",involvement=None,impact=None,start=s["start"],stop=s["stop"],
                              duration=s["stop"]-s["start"],label_basis=s["method"],
                              tags=r["tags"]+["screened_excerpt","same_camera_leadup" if source!="JAAD" else "JAAD"]))
    bench = [r for r in added if r["split"]=="publisher"]
    seen = {}
    for r in historical + added:
        for key in (("file",r["sha256"]),("group",r["recording_group"])):
            if seen.setdefault(key,r["split"]) != r["split"]:
                raise ValueError("A file or source group crossed splits: "+str(key))
    write_json("data/expanded-manifest.json",historical+added)
    write_json("data/locked-benchmark-manifest.json",historical+bench)
    write_json("reports/expansion-inventory.json",dict(media_files=dict(Counter(v["source"] for v in labels.values())),
               landmark_and_review_edges=len(edges),
               old_manifest_sha256=digest(local("data/manifest.json")),new_partitions={
               s:dict(Counter(r["label"] for r in added if r["split"]==s)) for s in sorted({r["split"] for r in added})},
               distinct_files_used=len({r["path"] for r in added}),excluded_full_clips=excluded,
               historical_overlap_uploads=sorted(banned),cross_split_uploads=sorted(cross_split_uploads)))
    return added


if __name__ == "__main__":
    configure()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory-only",action="store_true")
    args=p.parse_args()
    media=inventory()
    if not args.inventory_only:
        from .overlap import audit
        audit()
        print(Counter(r["split"] for r in build(media)))
