"""Compare within-recording timing supervision with the original CCD model."""
import csv
from collections import Counter

import torch

from .metrics import choose_threshold, report
from .model import (Windows, development_signature, restore, runtime, save_atomic, score,
                    train_candidate, verify_media)
from .storage import digest, local, read_json, write_json


def prefix(row, stop):
    return dict(row, start=0, stop=stop, duration=stop, label="ambiguous", involvement=None,
                impact=None, end=None, tags=["lead_up"])


def timing_rows(rows, review_path):
    parents = {r["path"]:r for r in rows if r["source"]=="CCD" and r["label"]=="crash"
               and r["split"] in {"train","selection","threshold"} and r.get("stop") is None}
    leadups = {path:prefix(row,round(row["impact"]-.8,3)) for path,row in parents.items()
               if row["split"]=="train" and row["impact"] is not None and row["impact"]>=2.3}
    controls = []
    seen = set()
    with local(review_path).open(encoding="utf8",newline="") as stream:
        for item in csv.DictReader(stream):
            row = parents.get(item["path"])
            if row is None:
                continue
            if row["split"] != item["split"]:
                # A changed source-group assignment cannot silently transfer a reviewed
                # development example to another partition.
                continue
            start,stop = float(item["start"]),float(item["stop"])
            if row["path"] in seen or start!=0 or not 0<stop<=row["impact"]-.8+1e-6:
                raise ValueError(f"Invalid or duplicate timing review for {row['path']}")
            seen.add(row["path"])
            if item["label"]=="ambiguous":
                leadups.pop(row["path"],None)
            elif item["label"]=="no_crash":
                controls.append(dict(prefix(row,stop),label="no_crash",tags=["reviewed_lead_up"]))
            else:
                raise ValueError(f"Invalid timing review label for {row['path']}")
    return leadups,controls


def refine(manifest, baseline, output, reviews, epochs):
    if local(baseline)==local(output) or epochs<1:
        raise ValueError("Use separate baseline and release paths and at least one epoch")
    rows = read_json(manifest)
    bundle = torch.load(local(baseline),weights_only=True,map_location="cpu")
    if bundle["development_sha256"]!=development_signature(rows):
        raise ValueError("Baseline and development partitions differ")
    base = local("models/backbone")
    encoder_hash = digest(base/"model.safetensors")
    if encoder_hash != bundle["encoder_sha256"]:
        raise ValueError("The original backbone differs from the baseline's encoder")
    leadups,controls = timing_rows(rows,reviews)
    control_counts = Counter(r["split"] for r in controls)
    if any(not control_counts[s] for s in ("train","selection","threshold")):
        raise ValueError("Matching reviewed no-crash lead-ups are required in each development split")
    train,select,calibration = ([r for r in rows if r["split"]==s] for s in ("train","selection","threshold"))
    verify_media(train+select+calibration)
    train += [r for r in controls if r["split"]=="train"]*4
    select += [r for r in controls if r["split"]=="selection"]
    calibration += [r for r in controls if r["split"]=="threshold"]
    device = runtime()
    spec = bundle["preprocessing"]
    def cached(model):
        return Windows(model,device,spec,encoder_hash,False,cache_blocks=2)
    def measure(scored,operating):
        matched = [r for r in scored if "reviewed_lead_up" in r["tags"]]
        return dict(**operating,reviewed_prefixes=len(matched),
                    flagged_prefixes=sum(r["score"]>=operating["threshold"] for r in matched))
    original = restore(bundle,device)
    original_scores = score(select,cached(original))
    baseline_point = measure(original_scores,choose_threshold(original_scores))
    del original
    candidate,windows,_ = train_candidate(train,select,base,encoder_hash,spec["seconds"],bundle["joint"],
                                         2,epochs,device,cache_tail=2,initial_state=bundle["state"],leadups=leadups)
    candidate_scores = score(select,windows)
    candidate_point = measure(candidate_scores,choose_threshold(candidate_scores))
    def rank(point):
        return point["precision"],point["recall"],-point["flagged_prefixes"]
    winner = "timing_refined" if rank(candidate_point)>rank(baseline_point) else "baseline"
    if winner=="timing_refined":
        bundle["state"] = candidate.state_dict()
    else:
        windows = cached(restore(bundle,device))
    calibrated = score(calibration,windows)
    operating = choose_threshold(calibrated)
    bundle.update(threshold=operating["threshold"],timing_variant=winner,
                  reviews_sha256=digest(local(reviews)),baseline_sha256=digest(local(baseline)))
    save_atomic(output,bundle)
    result = dict(selected=winner,model_sha256=digest(local(output)),baseline_sha256=bundle["baseline_sha256"],
                  selection=dict(baseline=baseline_point,timing_refined=candidate_point),
                  threshold=measure(calibrated,operating),threshold_set_report=report(calibrated,operating["threshold"]),
                  verified_controls=dict(control_counts),training_clips_with_paired_leadups=len(leadups),
                  paired_recording_groups=len({r["recording_group"] for r in leadups.values()}))
    write_json(local(output).with_suffix(".training.json"),result)
    return result
