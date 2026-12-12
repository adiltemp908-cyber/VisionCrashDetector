"""Compare crash and non-contact evidence using recording-disjoint development data."""
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .metrics import choose_threshold
from .model import development_signature, load, save_atomic, verify_media
from .refine import timing_rows
from .regions import RegionWindows, projection_matrix
from .storage import digest, local, read_json, write_json
from .temporal import kernel_matrix, sample_weights


def hard_label(row):
    return "near_miss" in row["tags"] and row["label"]=="no_crash"


class RegionClassifier(nn.Module):
    def __init__(self, width, projected):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(2*projected),nn.Linear(2*projected,96),nn.GELU())
        self.location = nn.Linear(96,1)
        self.scene = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,96),nn.GELU())
        self.window = nn.Sequential(nn.Linear(4*96,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3))
        self.saliencies = nn.Linear(128,2)
        self.outcome = nn.Sequential(nn.Linear(3*128,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.3),nn.Linear(96,3))

    def forward(self, full, patches, valid):
        before, after = patches.float().unbind(2)
        local_features = self.local(torch.cat(((before+after)*.5,after-before),dim=-1))
        focus = self.location(local_features).softmax(2)
        scene = self.scene(full)
        mean = (scene*valid[:,:,None]).sum(1,keepdim=True)/valid.sum(1)[:,None,None]
        window = self.window(torch.cat((scene,scene-mean,(focus*local_features).sum(2),local_features.mean(2)),dim=-1))
        scores = self.saliencies(window).masked_fill(~valid[:,:,None],-1e4)
        events = scores.softmax(1).transpose(1,2) @ window
        context = (window*valid[:,:,None]).sum(1)/valid.sum(1)[:,None]
        return self.outcome(torch.cat((events.flatten(1),context),dim=1)),scores


def conflict_descriptor(features, regions, evidence):
    # Compare the salient encounter with its surroundings and retain local motion.
    attention = evidence(features).softmax(0)
    event = (attention[:,None]*features).sum(0)
    patches = regions.float()
    motion = (patches[:,1]-patches[:,0]).abs()
    return torch.cat((features.mean(0), event, features.std(0,unbiased=False),
                      (attention[:,None]*motion.amax(1)).sum(0), motion.mean((0,1))))


def fuse(base, classes, expert, neural_weight, verifier_weight, miss_penalty):
    crash = classes[...,2]-classes[...,:2].logsumexp(-1)
    near = classes[...,1]-classes[...,2]
    return (1-neural_weight)*base + neural_weight*crash + verifier_weight*expert - miss_penalty*F.softplus(near)


class NearMissHead(nn.Module):
    def __init__(self,width,projected,seeds,supports,neural_weight,verifier_weight,miss_penalty):
        super().__init__()
        self.nets = nn.ModuleList(RegionClassifier(width,projected) for _ in range(seeds))
        self.mix = neural_weight,verifier_weight,miss_penalty
        if verifier_weight:
            dim = 3*width+2*projected
            self.register_buffer("scale",torch.ones(dim))
            self.register_buffer("support",torch.zeros(supports,dim))
            self.register_buffer("coef",torch.zeros(supports))
            self.register_buffer("bias",torch.zeros(()))

    def forward(self, features, regions, baseline):
        base = baseline(features)
        valid = torch.ones(1,len(features),dtype=torch.bool,device=features.device)
        classes = (torch.stack([net(features[None],regions[None],valid)[0][0] for net in self.nets]).mean(0)
                   if self.nets else features.new_zeros(3))
        expert = features.new_zeros(())
        if self.mix[1]:
            x = conflict_descriptor(features,regions,baseline.evidence)/self.scale
            similarity = (-(self.support-x).square().mean(1)).exp()
            expert = 2*(similarity @ self.coef + self.bias)
        return fuse(base,classes,expert,*self.mix)


def collect_regions(rows, windows):
    items = []
    for row in rows:
        starts,full,patches = windows.get_regions(row)
        items.append((torch.tensor(starts),full.cpu(),patches.cpu()))
    return items


def batch(items,indices,device):
    selected = [items[i] for i in indices]
    starts = pad_sequence([x[0] for x in selected],batch_first=True,padding_value=-1).to(device)
    full = pad_sequence([x[1] for x in selected],batch_first=True).to(device)
    patches = pad_sequence([x[2] for x in selected],batch_first=True).to(device)
    return starts,full,patches


@torch.no_grad()
def predict_classes(net,items,device):
    net.eval()
    predicted = []
    for indices in torch.arange(len(items)).split(32):
        times,full,patches = batch(items,indices,device)
        predicted.append(net(full,patches,times>=0)[0].cpu())
    return torch.cat(predicted)


def contact_times(rows):
    # Match the published event to the exact excerpt before treating it as weak timing supervision.
    times = [r["impact"] if r["impact"] is not None else
             r.get("publisher_contact_seconds_in_encoded_clip",-1.) for r in rows]
    crowd = {Path(r["path"]).stem:(i,r) for i,r in enumerate(rows)
             if r["source"]=="CROWD Crash" and r["label"]=="crash"}
    used = 0
    with local("data/crowd/crash_segments.csv").open(encoding="utf8",newline="") as stream:
        for item in csv.DictReader(stream):
            hit = crowd.get(item["segment_id"])
            if hit is None or not item["impact_time_in_video"]:
                continue
            i,r = hit
            onset = float(item["impact_time_in_video"])-r["source_start"]
            if abs(float(item["start_time"])-r["source_start"])<.03 and 0<=onset<r["duration"]:
                times[i]=onset
                used+=1
    return torch.tensor(times),used


def locked_stats(rows,scores,threshold):
    scores=np.asarray(scores)
    positive=np.array([r["label"]=="crash" for r in rows])
    hard=np.array([hard_label(r) for r in rows])
    predicted=scores>=threshold
    tp=int((predicted & positive).sum())
    fp=int((predicted & ~positive).sum())
    return dict(caught=tp,false_alarms=fp,near_miss_false_alarms=int((predicted & hard).sum()),
                precision=tp/max(tp+fp,1),recall=tp/positive.sum(),threshold=float(threshold))


def paired_point(rows,scores,reference,minimum_recall):
    # Search tied scores as a group. Reward additional true positives and reductions
    # in both total and near-miss false positives relative to the locked incumbent.
    order=np.argsort(-np.asarray(scores),kind="stable")
    ordered=np.asarray(scores)[order]
    pos=np.array([r["label"]=="crash" for r in rows])[order]
    hard=np.array([hard_label(r) for r in rows])[order]
    ends=np.flatnonzero(np.r_[ordered[:-1]!=ordered[1:],True])
    tp=pos.cumsum()[ends]
    fp=(~pos).cumsum()[ends]
    nm=hard.cumsum()[ends]
    precision=tp/(tp+fp)
    recall=tp/pos.sum()
    eligible=recall>=minimum_recall
    # One point of near-miss specificity gets the same weight as one point
    # of precision or recall. Prefer simultaneous gains whenever feasible.
    gains=np.stack((precision-reference["precision"],recall-reference["recall"],
                    (reference["near_miss_false_alarms"]-nm)/max(int(hard.sum()),1)))
    utility=gains.sum(0) + 2*np.minimum(gains,0).sum(0)
    feasible=eligible & (gains>1e-9).all(0)
    mask=feasible if feasible.any() else eligible
    idx=int(np.argmax(np.where(mask,utility,-np.inf)))
    return locked_stats(rows,scores,ordered[ends[idx]]),float(utility[idx]),bool(feasible.any())


def train_near_miss(manifest,baseline,output,epochs=14):
    if local(baseline)==local(output) or epochs<1:
        raise ValueError("Use a separate output path and positive epochs")
    cfg,w=load(baseline)
    rows=read_json(manifest)
    reviews="data/ccd-timing-reviews.csv"
    if (cfg["version"]!=2 or not cfg["clip_head"]["neural_weight"] or
        development_signature(rows)!=cfg["development_sha256"] or digest(local(reviews))!=cfg["reviews_sha256"]):
        raise ValueError("Expected a matching temporal baseline with a window evidence head")
    _,controls=timing_rows(rows,reviews)
    train,select,calib=[[r for r in rows+controls if r["split"]==s] for s in ("train","selection","threshold")]
    verify_media(train+select+calib)
    width=w.model.encoder.config.hidden_size
    projection=projection_matrix(width)
    device=w.device
    w=RegionWindows(w.model,device,w.spec,cfg["encoder_sha256"],projection,True)
    training,validation=collect_regions(train,w),collect_regions(select,w)
    incumbent=w.model.clip_head
    with torch.no_grad():
        base=torch.stack([incumbent(f.to(device)).cpu() for _,f,_ in validation])
        descriptors=torch.stack([conflict_descriptor(f.to(device),p.to(device),incumbent.evidence).cpu()
                                 for _,f,p in training+validation])
    # Learn contact versus non-contact within the same collection, so that
    # distinguishing a compilation from ordinary driving cannot solve this task.
    ids=[i for i,r in enumerate(train) if r["source"]=="CROWD Crash"]
    labels=[train[i]["label"]=="crash" for i in ids]
    scale=descriptors[ids].std(0,unbiased=False).clamp_min(.1)
    descriptors/=scale
    samples=descriptors[ids]
    gram=kernel_matrix(samples,samples,device)
    svm=SVC(kernel="precomputed",C=4.,class_weight="balanced").fit(gram,labels)
    support=samples[svm.support_]
    coef=torch.tensor(svm.dual_coef_[0],dtype=torch.float32)
    expert=2*(torch.from_numpy(kernel_matrix(descriptors[len(train):],support,device)) @ coef + float(svm.intercept_[0]))
    base_point=locked_stats(select,base.sigmoid(),cfg["threshold"])
    ref_recall=min(1.,base_point["recall"]+.015)
    targets=torch.tensor([2 if r["label"]=="crash" else int(hard_label(r) or "reviewed_lead_up" in r["tags"]) for r in train])
    source=torch.tensor([r["source"]=="CROWD Crash" for r in train])
    times,extra_times=contact_times(train)
    weights=torch.tensor(sample_weights(train),dtype=torch.float32)
    states,outputs,history=[],[],[]
    for seed in (42,107,211):
        torch.manual_seed(seed)
        net=RegionClassifier(width,projection.shape[1]).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.025)
        best=-np.inf
        hard_pos=torch.where(source & (targets==2))[0]
        hard_neg=torch.where(source & (targets==1))[0]
        for epoch in range(epochs):
            net.train()
            for main in torch.randperm(len(train)).split(36):
                # Include an actual crash and a close pass from the same source in each batch.
                indices=torch.cat((main,hard_pos[torch.randint(len(hard_pos),(6,))],
                                   hard_neg[torch.randint(len(hard_neg),(6,))]))
                starts,full,patches=batch(training,indices,device)
                y=targets[indices].to(device)
                out,sal=net(full,patches,starts>=0)
                loss=(F.cross_entropy(out,y,reduction="none",label_smoothing=.025)*weights[indices].to(device)).mean()
                difference=out[:,2]-out[:,1]
                margin=difference[-6:][None,:]-difference[-12:-6][:,None]
                loss=loss+.25*F.softplus(.5+margin).mean()
                onset=times[indices,None].to(device)
                covers=(starts>=0)&(starts<=onset)&(onset<=starts+w.spec["seconds"]+1e-5)
                timed=covers.any(1)&(y==2)
                if timed.any():
                    att=sal[timed,:,0].log_softmax(1).masked_fill(~covers[timed],-1e4)
                    loss=loss-.25*att.logsumexp(1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
            cl=predict_classes(net,validation,device)
            logits=fuse(base,cl,expert,.35,1.,.25)
            point,quality,feasible=paired_point(select,logits.sigmoid(),base_point,ref_recall)
            if quality+int(feasible)>best:
                best=quality+int(feasible)
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                chosen=cl
                detail=dict(seed=seed,epoch=epoch+1,point=point)
        states.append(state)
        outputs.append(chosen)
        history.append(detail)
        print("Finished region classifier",seed,flush=True)
    classes=torch.stack(outputs).mean(0)
    best=None
    candidates=[]
    for neural in (0.,.3,.6):
        for verifier in (0.,.75,1.5,3.):
            for penalty in ((0.,.5) if neural else (0.,)):
                raw=fuse(base,classes,expert,neural,verifier,penalty)
                pt,q,ok=paired_point(select,raw.sigmoid(),base_point,ref_recall)
                candidate=dict(neural_weight=neural,verifier_weight=verifier,miss_penalty=penalty,
                               selection=pt,utility=q,improves_all=ok)
                candidates.append(candidate)
                if best is None or (ok,q)>best:
                    best=(ok,q)
                    winner=candidate
    kw={k:winner[k] for k in ("neural_weight","verifier_weight","miss_penalty")}
    spec=dict(width=width,projected=projection.shape[1],seeds=len(states) if kw["neural_weight"] else 0,
              supports=len(coef) if kw["verifier_weight"] else 0,**kw)
    head=NearMissHead(**spec)
    for net,state in zip(head.nets,states):
        net.load_state_dict(state)
    if kw["verifier_weight"]:
        head.scale.copy_(scale)
        head.support.copy_(support)
        head.coef.copy_(coef)
        head.bias.fill_(float(svm.intercept_[0]))
    w.model.near_miss_head=head.to(device).eval()
    base_scores,new_scores=[],[]
    with torch.no_grad():
        for r in calib:
            _,f,p=w.get_regions(r)
            base_scores.append(incumbent(f).sigmoid().item())
            new_scores.append(head(f,p,incumbent).sigmoid().item())
    reference=locked_stats(calib,base_scores,cfg["threshold"])
    point,_,ok=paired_point(calib,new_scores,reference,min(1.,reference["recall"]+.01))
    scored=[dict(r,score=s) for r,s in zip(calib,new_scores)]
    high=choose_threshold(scored,.99)
    cfg.update(version=5,state=w.model.state_dict(),projection=projection,near_miss_head=spec,
               threshold=point["threshold"],high_recall_threshold=high["threshold"],baseline_sha256=digest(local(baseline)))
    save_atomic(output,cfg)
    result=dict(model_sha256=digest(local(output)),baseline_sha256=cfg["baseline_sha256"],reference_selection=base_point,
                reference_calibration=reference,candidates=candidates,selected=winner,calibration=point,
                calibration_improves_all=ok,high_recall=high,networks=history,additional_crowd_timestamps=extra_times,
                publisher_annotations_sha256=digest(local("data/crowd/crash_segments.csv")),
                verifier_training_clips=len(ids),training_near_misses=sum(hard_label(r) for r in train))
    write_json(local(output).with_suffix(".training.json"),result)
    return result
