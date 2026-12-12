"""Use a four-second view to verify contact and identify non-contact encounters."""
import numpy as np
import torch
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F

from .metrics import choose_threshold
from .model import Windows, development_signature, load, save_atomic, verify_media
from .near_miss import hard_label, locked_stats, paired_point
from .refine import timing_rows
from .storage import digest, local, read_json, write_json
from .temporal import descriptor, kernel_matrix, sample_weights


def apply_verifiers(regional, temporal, margins, blend):
    base, crash, encounter, near = blend
    return ((1-base)*regional + base*temporal + crash*margins[...,0]
            + encounter*margins[...,1] - near*F.softplus(margins[...,2]))


class LongVerifier(nn.Module):
    def __init__(self,dimension,supports,blend):
        super().__init__()
        self.blend=blend
        self.register_buffer("scale",torch.ones(dimension))
        self.register_buffer("vectors",torch.zeros(supports,dimension))
        self.register_buffer("coef",torch.zeros(supports,3))
        self.register_buffer("bias",torch.zeros(3))

    def forward(self, regional, temporal, features):
        x=descriptor(features)/self.scale
        similarities=(-(self.vectors-x).square().mean(1)).exp()
        margins=2*(similarities @ self.coef + self.bias)
        return apply_verifiers(regional,temporal,margins,self.blend)


def train_long(manifest,regional,baseline,output):
    if local(output) in (local(regional),local(baseline)):
        raise ValueError("Use a separate output for the two-duration model")
    cfg,w=load(regional,verified_cache=True)
    reference=read_json(local(baseline).with_suffix(".training.json"))
    rows=read_json(manifest)
    if (cfg["version"]!=5 or cfg["baseline_sha256"]!=digest(local(baseline)) or
        cfg["development_sha256"]!=development_signature(rows) or
        reference["model_sha256"]!=cfg["baseline_sha256"]):
        raise ValueError("Incompatible regional detector, baseline or development manifest")
    _,controls=timing_rows(rows,"data/ccd-timing-reviews.csv")
    train,select,calib=[[r for r in rows+controls if r["split"]==s] for s in ("train","selection","threshold")]
    verify_media(train+select+calib)
    long=Windows(w.model,w.device,dict(w.spec,seconds=4),cfg["encoder_sha256"],True)

    @torch.no_grad()
    def descriptors(part):
        return torch.stack([descriptor(long.get(row)[1]).cpu() for row in part])

    @torch.no_grad()
    def incumbent_scores(part):
        old,current=[],[]
        for r in part:
            _,f,p=w.get_regions(r)
            old.append(w.model.clip_head(f).cpu())
            current.append(w.model.near_miss_head(f,p,w.model.clip_head).cpu())
        return torch.stack(old),torch.stack(current)

    x=descriptors(train)
    scale=x.std(0,unbiased=False).clamp_min(.1)
    x/=scale
    gram=kernel_matrix(x,x,w.device)
    labels=np.array([r["label"]=="crash" for r in train])
    near=np.array([hard_label(r) for r in train])
    conflict=np.array([r["source"]=="CROWD Crash" for r in train])
    weights=sample_weights(train)
    coefs=torch.zeros(len(x),3)
    bias=torch.zeros(3)
    for k,(active,y) in enumerate(((np.ones(len(x),bool),labels),(conflict,labels),(np.ones(len(x),bool),near))):
        ids=np.flatnonzero(active)
        svm=SVC(C=4.,kernel="precomputed",class_weight="balanced")
        svm.fit(gram[np.ix_(ids,ids)],y[ids],sample_weight=weights[ids] if k==0 else None)
        coefs[ids[svm.support_],k]=torch.from_numpy(svm.dual_coef_[0]).float()
        bias[k]=float(svm.intercept_[0])
    support=coefs.ne(0).any(1)
    coefs=coefs[support]
    vectors=x[support]
    margins=2*(torch.from_numpy(kernel_matrix(descriptors(select)/scale,vectors,w.device)) @ coefs + bias)
    old,current=incumbent_scores(select)
    cutoff=reference["threshold"]["threshold"]
    previous=locked_stats(select,old.sigmoid(),cutoff)
    current_point=locked_stats(select,current.sigmoid(),cfg["threshold"])
    min_recall=min(1.,previous["recall"]+.015)
    best=None
    candidates=[]
    for base in (0.,.5,1.):
        for crash,encounter,near_penalty in ((0.,0.,0.),(.5,0.,.6),(.5,.75,1.2),(1.,1.,2.),(.25,1.5,2.5)):
            blend=(base,crash,encounter,near_penalty)
            out=apply_verifiers(current,old,margins,blend)
            pt,q,ok=paired_point(select,out.sigmoid(),previous,min_recall)
            config=dict(blend=blend,point=pt,utility=q,improves_all=ok)
            candidates.append(config)
            if best is None or (ok,q)>best:
                best=(ok,q)
                chosen=config
    head_spec=dict(dimension=x.shape[1],supports=len(vectors),blend=chosen["blend"])
    head=LongVerifier(**head_spec).to(w.device)
    head.scale.copy_(scale)
    head.vectors.copy_(vectors)
    head.coef.copy_(coefs)
    head.bias.copy_(bias)
    w.model.long_verifier=head.eval()
    old,current=incumbent_scores(calib)
    with torch.no_grad():
        scores=[head(v.to(w.device),b.to(w.device),long.get(row)[1]).sigmoid().item()
                for v,b,row in zip(current,old,calib,strict=True)]
    ref=locked_stats(calib,old.sigmoid(),cutoff)
    pt,utility,ok=paired_point(calib,scores,ref,min(1.,ref["recall"]+.01))
    high=choose_threshold([dict(r,score=v) for r,v in zip(calib,scores)],.99)
    uses_verifier=any(chosen["blend"])
    if uses_verifier:
        cfg.update(version=6,long_verifier=head_spec,state=w.model.state_dict())
    cfg.update(threshold=pt["threshold"],high_recall_threshold=high["threshold"],
               regional_sha256=digest(local(regional)))
    save_atomic(output,cfg)
    result=dict(model_sha256=digest(local(output)),baseline_sha256=cfg["baseline_sha256"],
                regional_sha256=cfg["regional_sha256"],manifest_sha256=cfg["manifest_sha256"],
                reference_selection=previous,regional_selection_at_locked_threshold=current_point,
                selected=chosen,candidates=candidates,reference_calibration=ref,calibration=pt,
                calibration_improves_all=ok,calibration_utility=utility,high_recall=high,uses_verifier=uses_verifier)
    write_json(local(output).with_suffix(".training.json"),result)
    return result
