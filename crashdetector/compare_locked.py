"""Compare released decisions on identical clips without moving either threshold."""
import argparse
from collections import Counter

import numpy as np

from .storage import read_json, write_json


def clip_key(row):
    return row["sha256"], row.get("start",0), row.get("stop")


def compare(reference_path,candidate_path,output):
    ref,cur = read_json(reference_path),read_json(candidate_path)
    if ref["split"] != cur["split"] or ref.get("manifest_sha256") != cur.get("manifest_sha256"):
        raise ValueError("Reports must use the same manifest and evaluation split")
    reference = {clip_key(r):r for r in ref["clips"]}
    current = {clip_key(r):r for r in cur["clips"]}
    if reference.keys() != current.keys() or len(reference)!=len(ref["clips"]) or len(current)!=len(cur["clips"]):
        raise ValueError("Clips or excerpt bounds differ, or a report contains duplicate clips")
    for key,r in reference.items():
        c=current[key]
        if (r["label"],r["recording_group"],set(r["tags"])) != (c["label"],c["recording_group"],set(c["tags"])):
            raise ValueError("Paired clip annotations differ")
    def prediction(report,row,mode):
        if mode=="standard":
            return row["score"]>=report["threshold"]
        return row.get("high_recall_score",row["score"])>=report[mode]["threshold"]
    modes={}
    for mode in ("standard","high_recall"):
        if mode!="standard" and (mode not in ref or mode not in cur):
            continue
        changes=Counter()
        contiguous={}
        for key,r in reference.items():
            if r["label"]=="ambiguous":
                continue
            actual=r["label"]=="crash"
            near=not actual and "near_miss" in r["tags"]
            before=prediction(ref,r,mode)
            after=prediction(cur,current[key],mode)
            if actual and before!=after:
                changes["crashes_recovered" if after else "newly_missed_crashes"]+=1
            if near and before!=after:
                changes["new_near_miss_alarms" if after else "near_miss_alarms_removed"]+=1
            group=contiguous.setdefault(r["recording_group"],np.zeros((2,6),dtype=np.int64))
            for i,p in enumerate((before,after)):
                group[i]+=[actual and p, (not actual) and p, actual and not p, near and p, near,1]
        groups=np.stack(list(contiguous.values()))
        def metrics(data):
            tp,fp,fn,nm,n,clips=data
            return dict(clips=int(clips),caught=int(tp),missed=int(fn),false_alarms=int(fp),near_misses=int(n),
                        near_miss_false_alarms=int(nm),precision=float(tp/(tp+fp)) if tp+fp else None,
                        recall=float(tp/(tp+fn)) if tp+fn else None)
        old,new=map(metrics,groups.sum(0))
        rng=np.random.default_rng(765)
        samples=groups[rng.integers(len(groups),size=(2000,len(groups)))].sum(1)
        tp,fp,fn=samples[:,:,0],samples[:,:,1],samples[:,:,2]
        with np.errstate(invalid="ignore",divide="ignore"):
            p=tp/(tp+fp)
            r=tp/(tp+fn)
        interval=lambda a: np.nanpercentile(100*(a[:,1]-a[:,0]),[2.5,97.5]).tolist()
        modes[mode]=dict(previous=old,candidate=new,decision_changes=dict(changes),
                         all_three_improve=bool(new["precision"]>old["precision"] and new["recall"]>old["recall"]
                                                and new["near_miss_false_alarms"]<old["near_miss_false_alarms"]),
                         paired_group_95pct_interval_pp=dict(precision=interval(p),recall=interval(r)))
    result=dict(split=ref["split"],manifest_sha256=ref.get("manifest_sha256"),reference_sha256=ref["model_sha256"],
                candidate_sha256=cur["model_sha256"],recording_groups=len(contiguous),modes=modes)
    write_json(output,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for argument in ("reference","candidate","output"):
        parser.add_argument(argument)
    args=parser.parse_args()
    compare(args.reference,args.candidate,args.output)
