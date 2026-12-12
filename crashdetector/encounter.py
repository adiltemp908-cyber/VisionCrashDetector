"""Separate vulnerable-road-user crashes and near misses during training."""
import numpy as np
import torch
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F

from .metrics import choose_threshold
from .model import development_signature, load, save_atomic, verify_media
from .near_miss import hard_label, locked_stats, paired_point
from .refine import timing_rows
from .storage import digest, local, read_json, write_json
from .temporal import kernel_matrix


def fit_expert_gate(manifest, challenger, baseline, specialist, specialist_manifest, output):
    from .contact import validate_specialist
    from .model import Windows, clip_evidence
    if local(output) in {local(p) for p in (challenger,baseline,specialist)}:
        raise ValueError("Choose a separate output for the combined classifier")
    rows=read_json(manifest)
    reviews="data/ccd-timing-reviews.csv"
    cfg,w=load(challenger,verified_cache=True)
    old,s=load(specialist)
    if cfg["version"] not in (5,6,7) or "expert_gate" in cfg or cfg["baseline_sha256"]!=digest(local(baseline)):
        raise ValueError("Expected a near-miss challenger derived from this temporal baseline")
    validate_specialist(cfg,old,rows,read_json(specialist_manifest),reviews)
    refmeta=read_json(local(baseline).with_suffix(".training.json"))
    if refmeta["model_sha256"]!=cfg["baseline_sha256"]:
        raise ValueError("Temporal baseline differs from its calibration report")
    refcut=refmeta["threshold"]["threshold"]
    _,controls=timing_rows(rows,reviews)
    select,calib=[[r for r in rows+controls if r["split"]==k] for k in ("selection","threshold")]
    verify_media(select+calib)
    fingerprint=digest(local(specialist))
    expert=Windows(s.model,s.device,s.spec,fingerprint,True)
    @torch.no_grad()
    def logits(part):
        vals=[]
        for row in part:
            value,_,f=clip_evidence(row,w)
            _,extra=expert.get(row)
            vals.append(torch.stack((value,w.model.clip_head(f),s.model.binary(extra).amax().clamp(-8,8))).cpu())
        return torch.stack(vals).unbind(1)
    def combined(values,weights):
        score,base,prior=values
        mix,up,down=weights
        return ((1-mix)*score+mix*base+up*prior.clamp_min(0)+down*prior.clamp_max(0)).sigmoid()
    selection=logits(select)
    prev=locked_stats(select,selection[1].sigmoid(),refcut)
    candidates=[]
    for weights in ((0.,0.,0.),(.25,.1,.4),(0.,.1,.4),(.15,.2,.4),(.3,.1,.8),(0.,.2,.8),(.15,0.,.65)):
        pt,q,ok=paired_point(select,combined(selection,weights),prev,min(1.,prev["recall"]+.015))
        candidates.append(dict(weights=weights,point=pt,utility=q,improves_all=ok))
    chosen=max(candidates,key=lambda c:(c["improves_all"],c["utility"]))
    calibration=logits(calib)
    ref=locked_stats(calib,calibration[1].sigmoid(),refcut)
    scores=combined(calibration,chosen["weights"])
    point,q,ok=paired_point(calib,scores,ref,min(1.,ref["recall"]+.01))
    scored=[dict(r,score=v) for r,v in zip(calib,scores.tolist())]
    high=choose_threshold(scored,.99)
    if any(chosen["weights"]):
        delta={k:v for k,v in old["state"].items() if k not in cfg["state"] or not torch.equal(v,cfg["state"][k])}
        cfg.update(expert_gate=chosen["weights"],specialist=dict(sha256=fingerprint,joint=old["joint"],delta=delta))
    cfg.update(threshold=point["threshold"],high_recall_threshold=high["threshold"],challenger_sha256=digest(local(challenger)))
    save_atomic(output,cfg)
    result=dict(model_sha256=digest(local(output)),baseline_sha256=cfg["baseline_sha256"],manifest_sha256=cfg["manifest_sha256"],
                challenger_sha256=cfg["challenger_sha256"],specialist_sha256=fingerprint,selected=chosen,
                reference_selection=prev,candidates=candidates,calibration=point,reference_calibration=ref,
                calibration_utility=q,calibration_improves_all=ok,high_recall=high)
    write_json(local(output).with_suffix(".training.json"),result)
    return result


def encounter_features(f,evidence):
    importance=evidence(f).softmax(0)
    third=max(1,(len(f)+2)//3)
    return torch.cat((f.mean(0),(importance[:,None]*f).sum(0),
                      f.std(0,unbiased=False),f[-third:].mean(0)-f[:third].mean(0)))


def adjust(base,margins,weights):
    contact,miss,vru=weights
    return base + contact*margins[...,0] - miss*F.softplus(margins[...,1]) + vru*F.softplus(margins[...,2])


class EncounterHead(nn.Module):
    def __init__(self,width,supports,weights):
        super().__init__()
        self.weights=weights
        self.register_buffer("scale",torch.ones(4*width))
        self.register_buffer("vectors",torch.zeros(supports,4*width))
        self.register_buffer("coef",torch.zeros(supports,3))
        self.register_buffer("bias",torch.zeros(3))

    def forward(self,f,baseline):
        x=encounter_features(f,baseline.evidence)/self.scale
        similarity=(-(self.vectors-x).square().mean(1)).exp()
        return adjust(baseline(f),2*(similarity @ self.coef+self.bias),self.weights)


def train_encounter(manifest,baseline,output):
    if local(output)==local(baseline):
        raise ValueError("Choose a separate output for the encounter classifier")
    cfg,w=load(baseline,verified_cache=True)
    rows=read_json(manifest)
    reviews="data/ccd-timing-reviews.csv"
    if (cfg["version"]!=2 or not cfg["clip_head"]["neural_weight"] or
        cfg["development_sha256"]!=development_signature(rows) or cfg["reviews_sha256"]!=digest(local(reviews))):
        raise ValueError("Expected a temporal baseline trained on matching development recordings")
    _,controls=timing_rows(rows,reviews)
    train,select,calib=[[r for r in rows+controls if r["split"]==s] for s in ("train","selection","threshold")]
    verify_media(train+select+calib)
    incumbent=w.model.clip_head
    @torch.no_grad()
    def features(part):
        desc,base=[],[]
        for r in part:
            _,f=w.get(r)
            desc.append(encounter_features(f,incumbent.evidence).cpu())
            if part is not train:
                base.append(incumbent(f).cpu())
        return torch.stack(desc),torch.stack(base) if base else None
    x,_=features(train)
    vx,old=features(select)
    scale=x.std(0,unbiased=False).clamp_min(.1)
    x/=scale
    gram=kernel_matrix(x,x,w.device)
    crash=np.array([r["label"]=="crash" for r in train])
    near=np.array([hard_label(r) for r in train])
    vru=np.array([bool({"vulnerable_road_user","cyclist"}.intersection(r["tags"])) for r in train]) & crash
    conflict=np.array([r["source"]=="CROWD Crash" for r in train])
    coef=torch.zeros(len(x),3)
    bias=torch.zeros(3)
    for col,(mask,label) in enumerate(((conflict,crash),(np.ones(len(x),bool),near),(~crash|vru,vru))):
        ids=np.flatnonzero(mask)
        svm=SVC(C=4.,kernel="precomputed",class_weight="balanced").fit(gram[np.ix_(ids,ids)],label[ids])
        coef[ids[svm.support_],col]=torch.from_numpy(svm.dual_coef_[0]).float()
        bias[col]=float(svm.intercept_[0])
    active=coef.ne(0).any(1)
    vectors,coef=x[active],coef[active]
    margins=2*(torch.from_numpy(kernel_matrix(vx/scale,vectors,w.device)) @ coef+bias)
    ref=locked_stats(select,old.sigmoid(),cfg["threshold"])
    best=None
    candidates=[]
    for contact in (.5,1.5):
        for miss in (.5,1.5,3.):
            for rescue in (.5,1.5,3.):
                weights=contact,miss,rescue
                out=adjust(old,margins,weights)
                pt,q,ok=paired_point(select,out.sigmoid(),ref,min(1.,ref["recall"]+.015))
                candidate=dict(weights=weights,point=pt,utility=q,improves_all=ok)
                candidates.append(candidate)
                if best is None or (ok,q)>best:
                    best=(ok,q)
                    chosen=candidate
    spec=dict(width=w.model.encoder.config.hidden_size,supports=len(vectors),weights=chosen["weights"])
    head=EncounterHead(**spec).to(w.device)
    head.scale.copy_(scale)
    head.vectors.copy_(vectors)
    head.coef.copy_(coef)
    head.bias.copy_(bias)
    w.model.encounter_head=head.eval()
    old,new=[],[]
    with torch.no_grad():
        for row in calib:
            _,f=w.get(row)
            old.append(incumbent(f).sigmoid().item())
            new.append(head(f,incumbent).sigmoid().item())
    refcal=locked_stats(calib,old,cfg["threshold"])
    pt,_,ok=paired_point(calib,new,refcal,min(1.,refcal["recall"]+.01))
    high=choose_threshold([dict(r,score=s) for r,s in zip(calib,new)],.99)
    cfg.update(version=7,state=w.model.state_dict(),encounter_head=spec,
               threshold=pt["threshold"],high_recall_threshold=high["threshold"],baseline_sha256=digest(local(baseline)))
    save_atomic(output,cfg)
    result=dict(model_sha256=digest(local(output)),baseline_sha256=cfg["baseline_sha256"],manifest_sha256=cfg["manifest_sha256"],
                reference_selection=ref,selected=chosen,candidates=candidates,reference_calibration=refcal,
                calibration=pt,calibration_improves_all=ok,high_recall=high,
                tagged_training_near_misses=int(near.sum()),tagged_vulnerable_road_user_crashes=int(vru.sum()))
    write_json(local(output).with_suffix(".training.json"),result)
    return result
