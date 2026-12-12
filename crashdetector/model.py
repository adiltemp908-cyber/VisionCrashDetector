import hashlib
import csv
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import VideoMAEConfig, VideoMAEForVideoClassification

from .metrics import choose_threshold, counts, decision, report, save_curve, summary
from .storage import digest, local, read_json, write_json
from .video import decode


class Detector(nn.Module):
    def __init__(self, encoder, norm, joint):
        super().__init__()
        self.encoder = encoder
        self.norm = norm
        self.binary = nn.Linear(encoder.config.hidden_size, 1)
        self.role = nn.Linear(encoder.config.hidden_size, 1) if joint else None

    @classmethod
    def from_base(cls, directory, joint, pretrained=True):
        if pretrained:
            base = VideoMAEForVideoClassification.from_pretrained(str(directory), local_files_only=True)
        else:
            base = VideoMAEForVideoClassification(VideoMAEConfig.from_dict(directory))
        return cls(base.videomae, base.fc_norm or nn.Identity(), joint)

    def features(self, pixels):
        return self.norm(self.encoder(pixel_values=pixels).last_hidden_state.mean(dim=1))

    def heads(self, features):
        return self.binary(features).flatten(), self.role(features).flatten() if self.role else None


def runtime():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess(frames, device, spec):
    values = torch.from_numpy(frames).to(device=device, dtype=torch.float32).permute(0,3,1,2)
    mean = values.new_tensor(spec["mean"])[None,:,None,None]
    std = values.new_tensor(spec["std"])[None,:,None,None]
    return ((values / 255 - mean) / std).unsqueeze(0)


def spec_for(base, model, seconds):
    cfg = read_json(base / "preprocessor_config.json")
    return dict(seconds=seconds, frames=model.encoder.config.num_frames, size=model.encoder.config.image_size,
                stride=1., mean=cfg["image_mean"], std=cfg["image_std"], padding=114)


def save_atomic(path, data, *, immutable_cache=False):
    target = local(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".partial") as f:
        tmp = Path(f.name)
    try:
        torch.save(data, tmp)
        if not (immutable_cache and target.is_file()):
            try:
                os.replace(tmp, target)
            except PermissionError:
                # Windows can lock a cache entry that another worker just
                # published and reopened. Both producers computed the same key.
                if not (immutable_cache and target.is_file()):
                    raise
    finally:
        tmp.unlink(missing_ok=True)


class Windows:
    def __init__(self, model, device, spec, base_hash, frozen, cache_blocks=0):
        self.model, self.device, self.spec = model, device, spec
        self.frozen = frozen
        self.cache_blocks = cache_blocks
        key = hashlib.sha256(json.dumps([base_hash,spec,3,str(device)], sort_keys=True).encode()).hexdigest()[:20]
        self.folder = local(".cache/features") / key

    def read_clip(self,row):
        clip = decode(local(row["path"]),self.spec["size"],self.spec["padding"])
        if row.get("stop") is not None or row.get("start"):
            clip = clip.excerpt(row.get("start",0),row.get("stop") or clip.duration)
        return clip

    def from_prefix(self,row,key,training,epoch):
        # Only cache the immutable blocks. Recompute the trainable tail on every visit.
        source = self.folder / f"prefix-{self.cache_blocks}" / (key+".pt")
        model,spec = self.model,self.spec
        layers = model.encoder.encoder.layer
        if source.exists():
            data = torch.load(source,map_location="cpu",weights_only=True,mmap=True)
            starts,hidden = data["starts"],data["hidden"]
        else:
            clip = self.read_clip(row)
            starts,states = [],[]
            with torch.no_grad(), torch.autocast(self.device.type,enabled=self.device.type=="cuda"):
                for start,frames in clip.windows(spec["seconds"],spec["frames"],spec["stride"]):
                    pixels = preprocess(frames,self.device,spec)
                    x = model.encoder.embeddings(pixels,None)
                    for layer in layers[:-self.cache_blocks]:
                        x = layer(x)
                    states.append(x.cpu())
                    starts.append(start)
            hidden = torch.cat(states)
            if shutil.disk_usage(local(".cache")).free > 25 * 1024**3:
                save_atomic(source,dict(starts=starts,hidden=hidden),immutable_cache=True)
        indices = training_indices(starts,row,spec["seconds"],epoch) if training else range(len(starts))
        values = []
        with torch.set_grad_enabled(training), torch.autocast(self.device.type,enabled=self.device.type=="cuda"):
            for i in indices:
                x = hidden[i:i+1].to(self.device)
                for layer in layers[-self.cache_blocks:]:
                    x = layer(x)
                if model.encoder.layernorm is not None:
                    x = model.encoder.layernorm(x)
                values.append(model.norm(x.mean(dim=1)).float())
        return [starts[i] for i in indices],torch.cat(values)

    def get(self, row, training=False, epoch=0):
        spec = self.spec
        key = f"{row.get('sha256','')}_{row.get('start',0)}_{row.get('stop')}"
        if self.cache_blocks and not self.frozen:
            return self.from_prefix(row,key,training,epoch)
        cache = self.folder / (key + ".pt") if self.frozen and "sha256" in row else None
        if cache is not None and cache.exists():
            item = torch.load(cache, weights_only=True, map_location="cpu")
            return item["starts"], item["features"].to(self.device)
        if self.cache_blocks and self.frozen:
            starts,result = self.from_prefix(row,key,False,epoch)
            save_atomic(cache,dict(starts=starts,features=result.detach().cpu()),immutable_cache=True)
            return starts,result
        clip = self.read_clip(row)
        windows = list(clip.windows(spec["seconds"],spec["frames"],spec["stride"]))
        if training and not self.frozen:
            idx = training_indices([s for s,_ in windows], row, spec["seconds"],epoch)
            windows = [windows[i] for i in idx]
        features = []
        for _,frames in windows:
            with torch.set_grad_enabled(training and not self.frozen):
                with torch.autocast(self.device.type, enabled=self.device.type=="cuda"):
                    value = self.model.features(preprocess(frames,self.device,spec))
                features.append(value.float())
        result = torch.cat(features)
        starts = [s for s,_ in windows]
        if cache is not None:
            save_atomic(cache, dict(starts=starts, features=result.detach().cpu()),immutable_cache=True)
        return starts, result


def training_indices(starts, row, seconds, epoch):
    impact = row["impact"]
    if row["label"] == "crash" and impact is None:
        return list(range(len(starts)))  # clip-level multiple-instance supervision
    eligible = [i for i,s in enumerate(starts) if impact is None or s <= impact <= s+seconds+1e-6]
    if not eligible:
        raise ValueError(f"No window covers the impact in {row['path']}")
    return [eligible[(int(row["sha256"][:8],16)+epoch) % len(eligible)]]


def clip_evidence(row, windows):
    if hasattr(windows.model, "near_miss_head"):
        _, features, regions = windows.get_regions(row)
    else:
        _, features = windows.get(row)
    if hasattr(windows.model, "clip_head"):
        head = windows.model.clip_head
        if hasattr(windows.model, "near_miss_head"):
            clip_logit = windows.model.near_miss_head(features, regions, head)
            if hasattr(windows.model, "long_verifier"):
                _,long_features = windows.long_windows.get(row)
                clip_logit = windows.model.long_verifier(clip_logit,head(features),long_features)
        elif hasattr(windows.model, "encounter_head"):
            clip_logit = windows.model.encounter_head(features,head)
        elif hasattr(windows.model, "contact_head"):
            clip_logit = windows.model.contact_head(features, head, row)
        else:
            clip_logit = head(features)
        role = windows.model.role
        own = role(features.mean(0)).squeeze() if role is not None else None
    else:
        logits, roles = windows.model.heads(features)
        i = int(logits.argmax())
        clip_logit, own = logits[i], roles[i] if roles is not None else None
    return clip_logit, own, features


@torch.no_grad()
def score(rows, windows, *, sensitive=False):
    windows.model.eval()
    scored = []
    for row in rows:
        clip_logit, own, features = clip_evidence(row, windows)
        if hasattr(windows, "expert_gate"):
            _, extra = windows.specialist.get(row)
            teacher = windows.specialist.model.binary(extra).amax().clamp(-8,8)
            prior, positive, negative = windows.expert_gate
            clip_logit = ((1-prior)*clip_logit + prior*windows.model.clip_head(features)
                          + positive*teacher.clamp_min(0) + negative*teacher.clamp_max(0))
        result = dict(row, score=float(clip_logit.sigmoid()),
                      own_score=float(own.sigmoid()) if own is not None else None)
        if sensitive and hasattr(windows, "specialist_weight"):
            _, extra = windows.specialist.get(row)
            prior = windows.specialist.model.binary(extra).amax().clamp(-8,8)
            mix = windows.specialist_weight
            result["high_recall_score"] = float(((1-mix)*clip_logit + mix*prior).sigmoid())
        scored.append(result)
    return scored


def train_candidate(train, select, base, base_hash, seconds, joint, blocks, epochs, device, cache_tail,
                    initial_state=None, leadups=None):
    torch.manual_seed(42)
    model = Detector.from_base(base,joint).to(device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model.encoder.requires_grad_(False)
    model.norm.requires_grad_(False)
    for block in list(model.encoder.encoder.layer)[-blocks:] if blocks else []:
        block.requires_grad_(True)
    windows = Windows(model,device,spec_for(base,model,seconds),base_hash,not blocks,cache_blocks=cache_tail)
    heads = list(model.binary.parameters()) + (list(model.role.parameters()) if model.role else [])
    params = [{"params": heads, "lr": 1e-3}]
    if blocks:
        params.append({"params":[p for p in model.encoder.parameters() if p.requires_grad], "lr":1e-5})
    optimizer = torch.optim.AdamW(params,weight_decay=0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type=="cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    best, state = (-1.,-1.), None
    for epoch in range(epochs):
        order = random.Random(42+epoch).sample(train,len(train))
        model.eval()
        if blocks:
            for layer in list(model.encoder.encoder.layer)[-blocks:]:
                layer.train()
        optimizer.zero_grad()
        for i,row in enumerate(order):
            starts, features = windows.get(row,training=True,epoch=epoch)
            if not blocks:
                features = features[training_indices(starts,row,seconds,epoch)]
            logits,roles = model.heads(features)
            winner = logits.argmax()
            y = float(row["label"] == "crash")
            loss = loss_fn(logits[winner],logits.new_tensor(y))
            if roles is not None and y and row["involvement"] in {"own","third_party"}:
                loss += 0.5 * loss_fn(roles[winner],roles.new_tensor(float(row["involvement"]=="own")))
            if y and leadups and row["path"] in leadups:
                # A lead-up can already look hazardous. Only require its score to
                # fall below the annotated impact in this same recording.
                _, before = windows.get(leadups[row["path"]],training=True,epoch=epoch)
                lead_logits,_ = model.heads(before)
                loss = loss + torch.nn.functional.softplus(1.0 + lead_logits.max() - logits[winner])
            batch = min(8,len(order)-(i//8)*8)
            scaler.scale(loss/batch).backward()
            if (i+1)%8 == 0 or i+1 == len(order):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        operating = choose_threshold(score(select,windows))
        rank = operating["precision"], operating["recall"]
        print(json.dumps(dict(seconds=seconds,joint=joint,unfrozen_blocks=blocks,epoch=epoch+1,
                              selection_precision=rank[0],selection_recall=rank[1])),flush=True)
        if rank > best:
            best = rank
            state = {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(state,strict=False)
    return model, windows, best


@torch.no_grad()
def attach_involvement_head(model,windows,train_rows,select):
    """Fit involvement on the selected frozen representation without changing crash scores."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    def examples(rows, use_impacts):
        features, labels = [], []
        for row in rows:
            if row["involvement"] not in {"own","third_party"}:
                continue
            starts, values = windows.get(row)
            if use_impacts and row["impact"] is not None:
                values = values[training_indices(starts,row,windows.spec["seconds"],0)]
            best = model.binary(values).flatten().argmax()
            features.append(values[best].cpu().numpy())
            labels.append(int(row["involvement"] == "own"))
        return np.asarray(features),np.asarray(labels)
    model.eval()
    x,y = examples(train_rows,True)
    vx,vy = examples(select,False)
    if len(np.unique(y)) != 2 or len(np.unique(vy)) != 2:
        return False
    probe = LogisticRegression(C=0.1,class_weight="balanced",max_iter=500).fit(x,y)
    if balanced_accuracy_score(vy,probe.predict(vx)) <= .5:
        return False
    role = nn.Linear(x.shape[1],1).to(windows.device)
    role.weight.copy_(torch.as_tensor(probe.coef_,device=windows.device))
    role.bias.copy_(torch.as_tensor(probe.intercept_,device=windows.device))
    model.role = role
    return True


def verify_media(rows):
    checked = {}
    for row in rows:
        path = local(row["path"])
        if path not in checked:
            checked[path] = digest(path)
        if checked[path] != row["sha256"]:
            raise ValueError(f"Video changed after manifest preparation: {path}")


def train(manifest="data/manifest.json", output="models/detector.pt", base="models/backbone",
          epochs=3, frozen_only=False, seconds=(2,4)):
    rows = read_json(manifest)
    train_rows, select, calib = ([r for r in rows if r["split"]==s] for s in ("train","selection","threshold"))
    if epochs < 1 or any(len({r["label"] for r in part}) != 2 for part in (train_rows,select,calib)):
        raise ValueError("Training requires positive epochs and both classes in each development split")
    verify_media(train_rows+select+calib)
    base = local(base)
    base_hash = digest(base / "model.safetensors")
    device = runtime()
    candidates = []
    # Persist only updated parameters for each candidate. A retry reuses finished runs.
    signature = [development_signature(rows),base_hash,epochs,str(device),digest(Path(__file__)),
                 digest(base/"preprocessor_config.json"),digest(base/"config.json")]
    key_dir = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:24]
    trial_dir = local(".cache/trials") / key_dir
    checkpoints = []
    for duration in seconds:
        for blocks in ([0] if frozen_only else [0,2]):
            for joint in (False,True):
                trial = trial_dir/f"{duration}-{blocks}-{int(joint)}.pt"
                if trial.exists():
                    run = torch.load(trial,map_location="cpu",weights_only=True)["candidate"]
                else:
                    model, windows, rank = train_candidate(train_rows,select,base,base_hash,duration,joint,blocks,epochs,device,
                                                           cache_tail=0 if frozen_only else 2)
                    run = dict(seconds=duration,joint=joint,unfrozen_blocks=blocks,
                               precision=rank[0],recall=rank[1])
                    updated = {n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
                    save_atomic(trial,dict(state=updated,preprocessing=windows.spec,candidate=run))
                    del model, windows
                candidates.append(run)
                checkpoints.append(trial)
                print(json.dumps(run),flush=True)
    def key(run):
        return run["precision"],run["recall"],run["joint"],-run["unfrozen_blocks"]
    binary = max((r for r in candidates if not r["joint"]),key=key)
    eligible = [r for r in candidates if r["precision"] >= binary["precision"] and r["recall"] >= binary["recall"]]
    selected = max(eligible,key=key)
    trial = torch.load(checkpoints[candidates.index(selected)],map_location="cpu",weights_only=True)
    model = Detector.from_base(base,selected["joint"]).to(device)
    model.load_state_dict(trial["state"],strict=False)
    windows = Windows(model,device,trial["preprocessing"],base_hash,not selected["unfrozen_blocks"])
    role_method = "joint" if selected["joint"] else "unknown_only"
    if not selected["joint"] and attach_involvement_head(model,windows,train_rows,select):
        role_method = "frozen_encoder_probe"
    threshold_rows = score(calib,windows)
    operating = choose_threshold(threshold_rows)
    bundle = dict(version=1,config=model.encoder.config.to_dict(),joint=model.role is not None,role_method=role_method,
                  state=model.state_dict(),preprocessing=windows.spec, candidate=selected,
                  threshold=operating["threshold"], role_threshold=0.7, manifest_sha256=digest(local(manifest)),
                  development_sha256=development_signature(rows),encoder_sha256=base_hash)
    save_atomic(output,bundle)
    errors = []
    for row in threshold_rows:
        predicted = decision(row["score"],row["own_score"],bundle["threshold"])
        if predicted["crash_detected"] != (row["label"] == "crash"):
            errors.append(dict(path=row["path"],start=row.get("start",0),stop=row.get("stop"),
                               label=row["label"],recording_group=row["recording_group"],**predicted))
    result = dict(device=str(device),candidates=candidates,selected=bundle["candidate"],role_method=role_method,threshold=operating,
                  model_sha256=digest(local(output)),manifest_sha256=bundle["manifest_sha256"],
                  partitions={s:dict(clips=len(part),recordings=len({r["recording_group"] for r in part}))
                              for s,part in (("train",train_rows),("selection",select),("threshold",calib))},
                  threshold_set_report=report(threshold_rows,bundle["threshold"]),threshold_set_errors=errors)
    write_json(local(output).with_suffix(".training.json"),result)
    return result


def restore(bundle,device):
    if bundle["version"] not in (1, 2, 3, 4, 5, 6, 7):
        raise ValueError("Unsupported model bundle")
    model = Detector.from_base(bundle["config"],bundle["joint"],False)
    if bundle["version"] >= 2:
        from .temporal import ClipHead
        model.clip_head = ClipHead(**bundle["clip_head"])
    if bundle["version"] in (3, 4):
        from .contact import ContactHead
        model.contact_head = ContactHead(**bundle["contact_head"])
    if bundle["version"] in (5, 6):
        from .near_miss import NearMissHead
        model.near_miss_head = NearMissHead(**bundle["near_miss_head"])
    if bundle["version"] == 6:
        from .long_context import LongVerifier
        model.long_verifier = LongVerifier(**bundle["long_verifier"])
    if bundle["version"] == 7:
        from .encounter import EncounterHead
        model.encounter_head = EncounterHead(**bundle["encounter_head"])
    model.load_state_dict(bundle["state"])
    return model.to(device).eval()


def load(path, *, verified_cache=False, sensitive=False):
    device = runtime()
    bundle = torch.load(local(path),map_location="cpu",weights_only=True)
    cache = verified_cache and bundle["version"] >= 2
    model = restore(bundle,device)
    if bundle["version"] in (5, 6):
        from .regions import RegionWindows
        windows = RegionWindows(model,device,bundle["preprocessing"],bundle["encoder_sha256"],bundle["projection"],cache)
        if bundle["version"] == 6:
            windows.long_windows = Windows(model,device,dict(windows.spec,seconds=4),bundle["encoder_sha256"],cache)
    else:
        windows = Windows(model,device,bundle["preprocessing"],bundle["encoder_sha256"],cache)
    if (sensitive and bundle["version"] == 4) or "expert_gate" in bundle:
        spec = bundle["specialist"]
        other = Detector.from_base(bundle["config"],spec["joint"],False)
        other.load_state_dict({k:spec["delta"][k] if k in spec["delta"] else bundle["state"][k]
                               for k in other.state_dict()})
        windows.specialist = Windows(other.to(device).eval(),device,bundle["preprocessing"],spec["sha256"],cache)
        if "expert_gate" in bundle:
            windows.expert_gate = bundle["expert_gate"]
        else:
            windows.specialist_weight = spec["weight"]
    return bundle, windows


def predict(path, bundle, high_recall=False, balanced=False):
    config, windows = load(bundle,sensitive=high_recall)
    return predict_loaded(path, config, windows, high_recall, balanced)


def predict_loaded(path, config, windows, high_recall=False, balanced=False):
    if high_recall and balanced:
        raise ValueError("Choose one operating point")
    key = "balanced_threshold" if balanced else "high_recall_threshold" if high_recall else "threshold"
    if key not in config:
        raise ValueError(f"This bundle has no calibrated {key}")
    threshold = config[key]
    row = score([dict(path=path)],windows,sensitive=high_recall)[0]
    return decision(row.get("high_recall_score",row["score"]),row["own_score"],threshold,config.get("role_threshold",0.7))


def development_signature(rows):
    used = [r for r in rows if r["split"] in {"train","selection","threshold"}]
    encoded = json.dumps(sorted(used,key=lambda r:r["path"]),sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def evaluate(manifest,bundle,output,split="external"):
    config, windows = load(bundle,verified_cache=True,sensitive=True)
    all_rows = read_json(manifest)
    if development_signature(all_rows) != config["development_sha256"]:
        raise ValueError("Manifest changed in a development split. Repeat the overlap audit before evaluating.")
    rows = [r for r in all_rows if r["split"]==split]
    if not rows:
        raise ValueError(f"No eligible {split} clips in the manifest")
    verify_media(rows)
    scored = score(rows,windows,sensitive=True)
    result = report(scored,config["threshold"],config.get("role_threshold",0.7))
    confirmed = [r for r in scored if r["label"] != "ambiguous"]
    for mode in ("balanced", "high_recall"):
        if mode+"_threshold" in config:
            cutoff = config[mode+"_threshold"]
            operating_rows = ([dict(r,score=r.get("high_recall_score",r["score"])) for r in confirmed]
                              if mode=="high_recall" else confirmed)
            result[mode] = dict(threshold=cutoff, overall=summary(counts(operating_rows, cutoff)))
    if split=="publisher":
        result["manifest_sha256"]=digest(local(manifest))
        result["label_protocol"]="Publisher annotations and explicitly tagged model-screened excerpts or events"
        result["by_source"]={source:summary(counts([r for r in scored if r["source"]==source],config["threshold"]))
                             for source in sorted({r["source"] for r in scored})}
    # Paired diagnostic on the same camera, scene, and recording. Prefixes can
    # show approach cues, so keep these outside the labeled confusion matrix.
    timed = [r for r in scored if r["label"]=="crash" and r["impact"] is not None and r["impact"] >= 1.5]
    prefixes = [dict(r,stop=r.get("start",0)+r["impact"]-0.5) for r in timed]
    prefix_scores = score(prefixes,windows)
    result["pre_impact_check"] = {
        "clips":len(prefixes),
        "flagged_before_annotated_crash":sum(r["score"] >= config["threshold"] for r in prefix_scores),
        "median_full_minus_prefix_score":float(np.median([a["score"]-b["score"] for a,b in zip(timed,prefix_scores)]))
                                          if timed else None,
        "gap_before_impact_seconds":0.5,
    }
    # Move impact near the start while retaining the original impact and aftermath.
    near_start = [dict(r,start=r.get("start",0)+max(0.,r["impact"]-.1)) for r in timed
                  if r["impact"]+.2 <= r["duration"]]
    early = score(near_start,windows)
    caught = sum(r["score"] >= config["threshold"] for r in early)
    result["early_impact_check"] = dict(clips=len(early),caught=caught,missed=len(early)-caught,
                                        recall=caught/len(early) if early else None,lead_in_seconds=.1)
    if split=="internal":
        parents = {r["path"]:r for r in timed if r.get("source")=="CCD"}
        reviewed = []
        with local("data/ccd-timing-test.csv").open(encoding="utf8",newline="") as stream:
            for item in csv.DictReader(stream):
                parent = parents.get(item["path"])
                if parent is None:
                    continue
                start,stop = float(item["start"]),float(item["stop"])
                if item["split"]!="internal" or start!=0 or not 0<stop<=parent["impact"]-.8+1e-6:
                    raise ValueError("Invalid held-out timing review")
                reviewed.append(dict(parent,start=start,stop=stop,label=item["label"]))
        matches = score([r for r in reviewed if r["label"]=="no_crash"],windows)
        result["reviewed_no_crash_leadups"] = dict(clips=len(matches),
            false_alarms=sum(r["score"]>=config["threshold"] for r in matches),
            ambiguous_excluded=sum(r["label"]=="ambiguous" for r in reviewed),
            recording_groups=len({r["recording_group"] for r in matches}))
    result.update(model_sha256=digest(local(bundle)),threshold=config["threshold"],split=split,clips=scored)
    write_json(output,result)
    save_curve(result,local(output).with_suffix(".pr.png"))
    return result
