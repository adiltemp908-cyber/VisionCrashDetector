"""Learn contact evidence from neighboring video windows and tracked motion."""
import cv2
import numpy as np
import torch
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .metrics import choose_threshold, counts, summary
from .model import Windows, development_signature, load, save_atomic, score, verify_media
from .motion import read_motion
from .refine import timing_rows
from .storage import digest, local, read_json, write_json
from .temporal import collect, kernel_matrix, sample_weights


class ContactWindows(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.GELU())
        self.classify = nn.Sequential(nn.Linear(4*96, 96), nn.LayerNorm(96), nn.GELU(),
                                      nn.Dropout(.35), nn.Linear(96, 1))

    def forward(self, x, valid):
        hidden = self.project(x)
        mean = (hidden * valid.unsqueeze(-1)).sum(1, keepdim=True) / valid.sum(1)[:,None,None]
        prev = torch.cat((hidden[:,:1], hidden[:,:-1]), dim=1)
        following = torch.cat((hidden[:,1:], hidden[:,-1:]), dim=1)
        has_next = torch.cat((valid[:,1:], torch.zeros_like(valid[:,:1])), dim=1)
        following = torch.where(has_next.unsqueeze(-1), following, hidden)
        context = torch.cat((hidden, hidden-mean, hidden-prev, following-hidden), dim=-1)
        return self.classify(context).squeeze(-1).masked_fill(~valid, -1e4)


def event_descriptor(features, incumbent):
    # Anchor both appearance and change to the strongest event in this particular clip.
    evidence = incumbent.evidence(features)
    peak = int(evidence.argmax())
    neighborhood = features[max(0,peak-1):peak+2].mean(0)
    weights = evidence.softmax(0)
    background = ((-evidence).softmax(0)[:,None] * features).sum(0)
    return torch.cat((neighborhood, (weights[:,None] * features).sum(0) - background,
                      features.std(0,unbiased=False)))


class ContactHead(nn.Module):
    def __init__(self, width, seeds, supports, motion_mix, weights):
        super().__init__()
        self.nets = nn.ModuleList(ContactWindows(width) for _ in range(seeds))
        self.weights, self.motion_mix = weights, motion_mix
        if supports:
            self.register_buffer("event_scale", torch.ones(3*width))
            self.register_buffer("events", torch.zeros(supports,3*width))
            if motion_mix:
                self.register_buffer("motion_center", torch.zeros(75))
                self.register_buffer("motion_scale", torch.ones(75))
                self.register_buffer("motions", torch.zeros(supports,75))
            self.register_buffer("coef", torch.zeros(supports))
            self.register_buffer("bias", torch.zeros(()))

    def forward(self, features, incumbent, row):
        old, neural, kernel = self.weights
        logit = old * incumbent(features) if old else features.new_zeros(())
        if neural:
            valid = torch.ones(1,len(features),dtype=torch.bool,device=features.device)
            logit = logit + neural * torch.stack([net(features[None],valid).max() for net in self.nets]).mean()
        if kernel:
            event = event_descriptor(features,incumbent) / self.event_scale
            sim = (-(self.events-event).square().mean(1)).exp()
            if self.motion_mix:
                motion = torch.as_tensor(read_motion(row),device=features.device)
                motion = ((motion-self.motion_center)/self.motion_scale).clamp(-5,5)
                m = (-(self.motions-motion).square().mean(1)).exp()
                sim = (1-self.motion_mix)*sim + self.motion_mix*(.5*m+.5*m*sim)
            logit = logit + 2*kernel*(sim @ self.coef + self.bias)
        return logit


def points(rows, logits):
    scores = [dict(label=r["label"],score=p) for r,p in zip(rows,logits.sigmoid().tolist(),strict=True)]
    return [choose_threshold(scores, target) for target in (.95,.99)]


def quality(pair):
    return sum(p["precision"] for p in pair)/2


def train_window_nets(features, starts, rows, select_x, select, seconds, device, epochs):
    labels = torch.tensor([r["label"]=="crash" for r in rows],dtype=torch.float32)
    impact = torch.tensor([r["impact"] if r["impact"] is not None else
                           r.get("publisher_contact_seconds_in_encoded_clip",-1.) for r in rows])
    weights = torch.as_tensor(sample_weights(rows),dtype=torch.float32)
    selected, val_scores, history = [], [], []
    for seed in (17, 73, 137):
        torch.manual_seed(seed)
        net = ContactWindows(features[0].shape[-1]).to(device)
        opt = torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.025)
        best = -1.
        for epoch in range(epochs):
            net.train()
            for ids in torch.randperm(len(rows)).split(48):
                x = pad_sequence([features[i] for i in ids],batch_first=True).to(device)
                t = pad_sequence([starts[i] for i in ids],batch_first=True,padding_value=-1).to(device)
                y, onset = labels[ids].to(device), impact[ids,None].to(device)
                valid = t >= 0
                logits = net(x,valid)
                covers = valid & (t <= onset) & (t+seconds >= onset-1e-5)
                positive = logits.masked_fill(~torch.where(covers.any(1,keepdim=True),covers,valid),-1e4).amax(1)
                loss = F.binary_cross_entropy_with_logits(logits.amax(1), y, reduction="none")
                loss += .45 * F.binary_cross_entropy_with_logits(positive,y,reduction="none")
                before = valid & (t+seconds <= onset-.5)
                paired = before.any(1) & covers.any(1) & y.bool()
                if paired.any():
                    # The prefix branch can only see the pre-contact windows.
                    early = net(x[paired],before[paired]).amax(1)
                    loss[paired] += .65 * F.softplus(1 + early-positive[paired])
                opt.zero_grad()
                (loss*weights[ids].to(device)).mean().backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.)
                opt.step()
            net.eval()
            with torch.no_grad():
                predictions = []
                for off in range(0,len(select_x),64):
                    batch = select_x[off:off+64]
                    x = pad_sequence(batch,batch_first=True).to(device)
                    lengths = torch.tensor([len(f) for f in batch],device=device)
                    valid = torch.arange(x.shape[1],device=device) < lengths[:,None]
                    predictions.append(net(x,valid).amax(1).cpu())
                pred = torch.cat(predictions)
            pair = points(select,pred)
            if quality(pair) > best:
                best = quality(pair)
                state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                chosen, detail = pred, dict(seed=seed,epoch=epoch+1,points=pair)
        selected.append(state)
        val_scores.append(chosen)
        history.append(detail)
    return selected, torch.stack(val_scores).mean(0), history


def train_contact(manifest, baseline, output, epochs=12, reviews="data/ccd-timing-reviews.csv"):
    if local(output)==local(baseline) or epochs < 1:
        raise ValueError("Choose a separate output and at least one epoch")
    rows = read_json(manifest)
    config,w = load(baseline)
    if (config["version"] != 2 or not config["clip_head"]["neural_weight"] or
        config["development_sha256"] != development_signature(rows) or
        config["reviews_sha256"] != digest(local(reviews))):
        raise ValueError("Expected a temporal baseline trained on the same development clips and reviews")
    _,controls = timing_rows(rows,reviews)
    train,select,calib = [[r for r in rows+controls if r["split"]==s] for s in ("train","selection","threshold")]
    verify_media(train+select+calib)
    w = Windows(w.model,w.device,w.spec,config["encoder_sha256"],True)
    features,starts = collect(train,w)
    vx,_ = collect(select,w)
    incumbent = w.model.clip_head
    with torch.no_grad():
        old = torch.stack([incumbent(f.to(w.device)).cpu() for f in vx])
        events = torch.stack([event_descriptor(f.to(w.device),incumbent).cpu() for f in features+vx])
    n = len(train)
    event_scale = events[:n].std(0,unbiased=False).clamp_min(.1)
    events /= event_scale
    event_kernel = kernel_matrix(events,events[:n],w.device)
    states,neural,history = train_window_nets(features,starts,train,vx,select,w.spec["seconds"],w.device,epochs)
    print("Completed local-window training",flush=True)
    cv2.setNumThreads(1)
    motions = torch.from_numpy(np.stack([read_motion(r) for r in train+select]))
    center = motions[:n].median(0).values
    scale = (torch.quantile(motions[:n],.9,dim=0)-torch.quantile(motions[:n],.1,dim=0)).clamp_min(.025)
    motions = ((motions-center)/scale).clamp(-5,5)
    motion_kernel = kernel_matrix(motions,motions[:n],w.device)
    weights = sample_weights(train)
    labels = [r["label"]=="crash" for r in train]
    width = features[0].shape[1]
    candidates = []
    best = -1.
    for motion_mix in (0., .35, .7):
        gram = (1-motion_mix)*event_kernel + motion_mix*(.5*motion_kernel+.5*motion_kernel*event_kernel)
        svm = SVC(kernel="precomputed", C=4.).fit(gram[:n],labels,sample_weight=weights)
        coef = torch.tensor(svm.dual_coef_[0],dtype=torch.float32)
        bias = float(svm.intercept_[0])
        kernel = 2*(torch.from_numpy(gram[n:,svm.support_]) @ coef + bias)
        for blend in ((1.,0.,0.),(.5,.5,0.),(.3,.3,.4),(.4,0.,.6),(0.,.5,.5)):
            a,b,c = blend
            if not c and motion_mix:
                continue
            pair = points(select,a*old+b*neural+c*kernel)
            candidate = dict(blend=blend,motion_mix=motion_mix,points=pair)
            candidates.append(candidate)
            if quality(pair) <= best:
                continue
            best = quality(pair)
            chosen = candidate
            spec = dict(width=width,seeds=len(states) if b else 0,supports=len(coef) if c else 0,
                        motion_mix=motion_mix if c else 0,weights=blend)
            head = ContactHead(**spec)
            for net,state in zip(head.nets,states):
                net.load_state_dict(state)
            if c:
                head.event_scale.copy_(event_scale)
                head.events.copy_(events[svm.support_])
                head.coef.copy_(coef)
                head.bias.fill_(bias)
                if motion_mix:
                    head.motion_center.copy_(center)
                    head.motion_scale.copy_(scale)
                    head.motions.copy_(motions[svm.support_])
    w.model.contact_head = head.to(w.device).eval()
    calibrated = score(calib,w)
    std,high = [choose_threshold(calibrated,target) for target in (.95,.99)]
    balanced = choose_threshold(calibrated, .975)
    config.update(version=3,state=w.model.state_dict(),contact_head=spec,threshold=std["threshold"],
                  balanced_threshold=balanced["threshold"],high_recall_threshold=high["threshold"],
                  candidate=chosen,baseline_sha256=digest(local(baseline)))
    save_atomic(output,config)
    result = dict(selected=chosen,candidates=candidates,networks=history,threshold=std,balanced=balanced,high_recall=high,
                  calibration_counts=[summary(counts(calibrated,p["threshold"])) for p in (std,high)],
                  model_sha256=digest(local(output)),baseline_sha256=config["baseline_sha256"],
                  manifest_sha256=config["manifest_sha256"])
    write_json(local(output).with_suffix(".training.json"),result)
    return result


def validate_specialist(cfg, prior, rows, old_rows, reviews):
    if (cfg["development_sha256"]!=development_signature(rows) or cfg["reviews_sha256"]!=digest(local(reviews)) or prior["version"]!=1 or
        prior["development_sha256"]!=development_signature(old_rows) or
        cfg["preprocessing"]!=prior["preprocessing"] or cfg["encoder_sha256"]!=prior["encoder_sha256"]):
        raise ValueError("Incompatible specialist, preprocessing or development manifests")
    # Audit all historical development roles against the new holdouts. Historical
    # training examples must also stay out of current selection and calibration.
    for key in ("recording_group","sha256"):
        for source_splits, destination_splits in (({"train"},{"selection","threshold","publisher","internal","external"}),
                ({"selection","threshold"},{"publisher","internal","external"})):
            seen = {r[key] for r in old_rows if r["split"] in source_splits}
            if any(r[key] in seen and r["split"] in destination_splits for r in rows):
                raise ValueError(f"Specialist overlap across partitions by {key}")


def fit_sensitive(manifest, contact, specialist, specialist_manifest, output, reviews="data/ccd-timing-reviews.csv"):
    if local(output) in {local(contact),local(specialist)}:
        raise ValueError("Use a separate output for the high-recall specialist")
    rows, old_rows = read_json(manifest), read_json(specialist_manifest)
    cfg,w = load(contact,verified_cache=True)
    prior,s = load(specialist)
    if cfg["version"] != 3:
        raise ValueError("Expected a contact classifier")
    validate_specialist(cfg,prior,rows,old_rows,reviews)
    _,controls = timing_rows(rows,reviews)
    select,calib = [[r for r in rows+controls if r["split"]==s] for s in ("selection","threshold")]
    verify_media(select+calib)
    fingerprint = digest(local(specialist))
    w.specialist = Windows(s.model,s.device,s.spec,fingerprint,True)
    contact_logits, specialist_logits = [], []
    with torch.no_grad():
        for row in select:
            _,features = w.get(row)
            contact_logits.append(w.model.contact_head(features,w.model.clip_head,row).item())
            _,extra = w.specialist.get(row)
            specialist_logits.append(s.model.binary(extra).amax().clamp(-8,8).item())
    base,expert = torch.tensor(contact_logits),torch.tensor(specialist_logits)
    candidates = []
    for mix in (0.,.1,.25,.4):
        pair = points(select,(1-mix)*base+mix*expert)
        candidates.append(dict(weight=mix,standard=pair[0],high_recall=pair[1]))
    best = max(candidates,key=lambda p:(p["high_recall"]["precision"],p["high_recall"]["recall"]))
    w.specialist_weight = best["weight"]
    calibrated = score(calib,w,sensitive=True)
    high = choose_threshold([dict(r,score=r["high_recall_score"]) for r in calibrated],.99)
    delta = {k:v for k,v in prior["state"].items() if k not in cfg["state"] or not torch.equal(v,cfg["state"][k])}
    cfg.update(version=4,high_recall_threshold=high["threshold"],
               specialist=dict(sha256=fingerprint,joint=prior["joint"],delta=delta,weight=best["weight"]))
    save_atomic(output,cfg)
    result = dict(selected=best,candidates=candidates,high_recall=high,
                  threshold=cfg["threshold"],balanced_threshold=cfg["balanced_threshold"],
                  contact_sha256=digest(local(contact)),specialist_sha256=fingerprint,
                  model_sha256=digest(local(output)),manifest_sha256=digest(local(manifest)))
    write_json(local(output).with_suffix(".training.json"),result)
    return result
