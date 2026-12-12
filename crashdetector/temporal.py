"""Fit clip-level crash classifiers on immutable two-second VideoMAE embeddings."""
from collections import Counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .metrics import choose_threshold, counts, summary
from .model import (Detector, Windows, development_signature, runtime, save_atomic,
                    spec_for, verify_media)
from .refine import timing_rows
from .storage import digest, local, read_json, write_json


def descriptor(features):
    # All operations also apply to a single window or a clip shorter than two seconds.
    third = max(1, (len(features) + 2) // 3)
    return torch.cat((features.mean(0), features.std(0, unbiased=False),
                      features[-third:].mean(0) - features[:third].mean(0)))


class EvidenceHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * width, 128), nn.LayerNorm(128),
                                 nn.GELU(), nn.Dropout(.3), nn.Linear(128, 1))

    def forward(self, x):
        # Compare each window with the start of its own recording.
        delta = x - x[..., :1, :]
        return self.net(torch.cat((x, delta), dim=-1)).squeeze(-1)


class ClipHead(nn.Module):
    def __init__(self, width, support_count, neural_weight):
        super().__init__()
        self.neural_weight = neural_weight
        if neural_weight:
            self.evidence = EvidenceHead(width)
        if neural_weight < 1:
            self.register_buffer("scale", torch.ones(3 * width))
            self.register_buffer("vectors", torch.zeros(support_count, 3 * width))
            self.register_buffer("coef", torch.zeros(support_count))
            self.register_buffer("bias", torch.zeros(()))

    def forward(self, features):
        result = features.new_zeros(())
        if self.neural_weight:
            result = self.neural_weight * self.evidence(features).amax()
        if self.neural_weight < 1:
            point = descriptor(features) / self.scale
            kernel = (-(self.vectors - point).square().mean(1)).exp()
            result = result + (1 - self.neural_weight) * 2 * (kernel @ self.coef + self.bias)
        return result


def collect(rows, windows):
    values, starts = [], []
    for row in rows:
        times, features = windows.get(row)
        starts.append(torch.tensor(times))
        values.append(features.detach().cpu())
    return values, starts


def sample_weights(rows):
    # Increase the contribution of less common source/class combinations while
    # limiting the influence of a single rare or noisy label.
    strata = [(r["source"], r["label"]) for r in rows]
    sizes = Counter(strata)
    weights = np.array([min(3., max(.5, (300 / sizes[k]) ** .5)) for k in strata])
    return weights / weights.mean()


def operating(rows, logits):
    predictions = [dict(r, score=float(p)) for r, p in zip(rows, logits.sigmoid().tolist(), strict=True)]
    return choose_threshold(predictions)


def rank(point):
    return point["precision"], point["recall"]


def evidence_logits(net, features, device):
    net.eval()
    parts = []
    with torch.no_grad():
        for offset in range(0, len(features), 64):
            batch = features[offset:offset+64]
            data = pad_sequence(batch, batch_first=True).to(device)
            lengths = torch.tensor([len(x) for x in batch], device=device)
            valid = torch.arange(data.shape[1], device=device) < lengths[:, None]
            parts.append(net(data).masked_fill(~valid, -torch.inf).amax(1).cpu())
    return torch.cat(parts)


def fit_evidence(train, features, starts, select, validation, weights, seconds, device):
    torch.manual_seed(42)
    net = EvidenceHead(features[0].shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0004)
    y = torch.tensor([r["label"] == "crash" for r in train], dtype=torch.float32)
    impacts = torch.tensor([r["impact"] if r["impact"] is not None else -1. for r in train])
    weights = torch.as_tensor(weights, dtype=torch.float32)
    best, history = None, []
    for epoch in range(16):
        net.train()
        for ids in torch.randperm(len(train)).split(48):
            x = pad_sequence([features[i] for i in ids], batch_first=True).to(device)
            times = pad_sequence([starts[i] for i in ids], batch_first=True, padding_value=-1).to(device)
            impact = impacts[ids, None].to(device)
            logits = net(x)
            valid = times >= 0
            covers = valid & (times <= impact) & (times + seconds + 1e-6 >= impact)
            eligible = torch.where(covers.any(1, keepdim=True), covers, valid)
            event = logits.masked_fill(~eligible, -torch.inf).amax(1)
            losses = F.binary_cross_entropy_with_logits(event, y[ids].to(device), reduction="none")
            before = valid & (times + seconds <= impact - .5)
            # Rank earlier footage below impact without assigning an absolute negative label.
            lead = logits.masked_fill(~before, -1e4).amax(1)
            loss = ((losses + .5 * F.softplus(1 + lead - event)) * weights[ids].to(device)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        scores = evidence_logits(net, validation, device)
        point = operating(select, scores)
        history.append(dict(epoch=epoch+1, **point))
        if best is None or rank(point) > rank(best[0]):
            best = point, {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}, scores
    return best[1], best[2], history


def kernel_matrix(a, b, device):
    # Gamma equals the inverse descriptor width after scaling.
    b = b.to(device)
    return torch.cat([(-torch.cdist(part.to(device), b).square() / b.shape[1]).exp().cpu()
                      for part in a.split(128)]).numpy()


def train_temporal(manifest, output, reviews="data/ccd-timing-reviews.csv", base="models/backbone"):
    rows = read_json(manifest)
    _, controls = timing_rows(rows, reviews)
    parts = [[r for r in rows + controls if r["split"] == split] for split in ("train", "selection", "threshold")]
    train, select, calib = parts
    if any({r["label"] for r in part} != {"crash", "no_crash"} for part in parts):
        raise ValueError("Each development split requires both confirmed classes")
    verify_media(train + select + calib)
    device, base = runtime(), local(base)
    model = Detector.from_base(base, False).to(device).eval()
    encoder_hash = digest(base / "model.safetensors")
    spec = spec_for(base, model, 2)
    windows = Windows(model, device, spec, encoder_hash, True)
    features, starts = collect(train, windows)
    validation, _ = collect(select, windows)
    weights = sample_weights(train)
    width = features[0].shape[1]
    neural_state, neural_scores, history = fit_evidence(
        train, features, starts, select, validation, weights, spec["seconds"], device)

    x = torch.stack([descriptor(f) for f in features])
    scale = x.std(0, unbiased=False).clamp_min(.1)
    x = x / scale
    vx = torch.stack([descriptor(f) for f in validation]) / scale
    gram, val_kernel = kernel_matrix(x, x, device), kernel_matrix(vx, x, device)
    y = [int(r["label"] == "crash") for r in train]
    best, candidates = None, []
    for penalty in (1., 8.):
        svm = SVC(C=penalty, kernel="precomputed").fit(gram, y, sample_weight=weights)
        coef = torch.tensor(svm.dual_coef_[0], dtype=torch.float32)
        bias = float(svm.intercept_[0])
        kernel_scores = 2 * (torch.from_numpy(val_kernel[:, svm.support_]) @ coef + bias)
        for mix in (0., .5, 1.):
            if mix == 1. and penalty != 1.:
                continue
            point = operating(select, mix * neural_scores + (1-mix) * kernel_scores)
            candidate = dict(neural_weight=mix, C=penalty if mix < 1 else None, **point)
            candidates.append(candidate)
            if best is None or rank(point) > rank(best):
                best = candidate
                head_spec = dict(width=width, support_count=0 if mix == 1 else len(coef), neural_weight=mix)
                head = ClipHead(**head_spec)
                if mix:
                    head.evidence.load_state_dict(neural_state)
                if mix < 1:
                    head.scale.copy_(scale)
                    head.vectors.copy_(x[svm.support_])
                    head.coef.copy_(coef)
                    head.bias.fill_(bias)
    model.clip_head = head.to(device).eval()

    def role_data(part, values):
        known = [(f.mean(0), int(r["involvement"] == "own")) for r,f in zip(part,values)
                 if r["label"] == "crash" and r["involvement"] in {"own","third_party"}]
        return ([x.numpy() for x,_ in known], [y for _,y in known])

    role_x, role_y = role_data(train, features)
    rv_x, rv_y = role_data(select, validation)
    if len(set(role_y)) == len(set(rv_y)) == 2:
        probe = LogisticRegression(C=.1, class_weight="balanced", max_iter=500).fit(role_x, role_y)
        if balanced_accuracy_score(rv_y, probe.predict(rv_x)) > .5:
            model.role = nn.Linear(width, 1, device=device)
            with torch.no_grad():
                model.role.weight.copy_(torch.from_numpy(probe.coef_))
                model.role.bias.copy_(torch.from_numpy(probe.intercept_))
    # Use the packaged scoring path for calibration, including exact threshold ties.
    from .model import score
    calibrated = score(calib, windows)
    threshold = choose_threshold(calibrated)
    high_recall = choose_threshold(calibrated, target=.99)
    bundle = dict(version=2, config=model.encoder.config.to_dict(), joint=model.role is not None,
                  state=model.state_dict(), preprocessing=spec, clip_head=head_spec,
                  threshold=threshold["threshold"], high_recall_threshold=high_recall["threshold"],
                  role_threshold=.7, candidate=best,
                  development_sha256=development_signature(rows), manifest_sha256=digest(local(manifest)),
                  reviews_sha256=digest(local(reviews)), encoder_sha256=encoder_hash)
    save_atomic(output, bundle)
    result = dict(selected=best, candidates=candidates, neural_epochs=history, threshold=threshold,
                  high_recall=high_recall,
                  partitions={s:len(p) for s,p in zip(("train","selection","threshold"),parts)},
                  auxiliary_reviewed_prefixes=dict(Counter(r["split"] for r in controls)),
                  threshold_confusion=summary(counts(calibrated,threshold["threshold"])),
                  model_sha256=digest(local(output)), manifest_sha256=bundle["manifest_sha256"],
                  reviews_sha256=bundle["reviews_sha256"])
    write_json(local(output).with_suffix(".training.json"), result)
    return result
